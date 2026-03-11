import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

import src.training.policy_runtime as policy_runtime


class _DummyGenerator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.diffusion_batch_mul = 1


class _DummyPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, *_args, **_kwargs):  # pragma: no cover
        raise RuntimeError("Not used in strictness tests.")


class _ThinkingPolicy(_DummyPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.thinking_mode = "last_only"


class _DummyEnv:
    def __init__(self, **kwargs) -> None:
        self.generator = kwargs["generator"]
        self.seq_len = 81
        self.log_prob_reward = False


class TestPolicyRuntimeStrictness(unittest.TestCase):
    def _base_cfg(self) -> object:
        return OmegaConf.create(
            {
                "generator_checkpoint": None,
                "freeze_generator": False,
                "save_policy": None,
                "run": {"device": "cpu", "seed": 0, "output_dir": "test_out"},
                "model": {"generator": {"diffusion_batch_mul": 1}},
                "data": {},
                "dataloader": {"num_workers": 0},
                "vae": {"enabled": False},
                "env": {
                    "latent": False,
                    "given_ratio": None,
                    "given_ratio_sampling": "per_update",
                    "classifier_path": "dummy_classifier.pth",
                },
                "policy": {"_target_": "dummy.Policy"},
                "logging": None,
                "optim": {"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999]},
                "grpo": {"lr": 1e-3, "total_updates": 0},
                "trainer": {
                    "generator_trainable_scope": "all",
                    "distributed_timeout_seconds": 60,
                    "precision": "fp32",
                    "policy_precision": "fp32",
                    "generator_precision": "fp32",
                    "generator_ema_decay": 0.0,
                    "compile_generator": False,
                    "online_encoding": False,
                    "batch_size": 2,
                    "generator_batch_size": 2,
                    "policy_ema_decay": 0.0,
                    "compile_policy": False,
                    "fid_distributed": False,
                    "eval_metrics": None,
                    "evaluation": {
                        "eval_only": False,
                        "interval": 0,
                        "sample_mode": "greedy",
                        "num_images": 8,
                        "eval_batch_size": 2,
                    },
                    "observability": {
                        "mode": "off",
                        "interval": 1,
                        "qualitative": {
                            "interval": 1,
                            "num_samples": 1,
                            "sample_mode": "greedy",
                            "fps": 4.0,
                            "dir": "qual",
                        },
                        "rollout_timing": {"interval": 1},
                    },
                    "checkpoint": {
                        "enabled": True,
                        "dir": "tmp_ckpts",
                        "interval": 0,
                        "keep_last": 0,
                        "save_best": False,
                        "best_metric": None,
                        "best_mode": "max",
                        "save_final": False,
                        "load_path": None,
                        "load_strict": True,
                    },
                },
            }
        )

    def _patched_runtime(self, generator: torch.nn.Module) -> ExitStack:
        stack = ExitStack()
        stack.enter_context(
            patch(
                "src.training.policy_runtime.init_distributed",
                return_value=(False, 0, 1, 0),
            )
        )
        stack.enter_context(patch("src.training.policy_runtime.set_seed", return_value=None))
        stack.enter_context(
            patch(
                "src.training.policy_runtime.build_generator_from_cfg",
                return_value=(
                    generator,
                    {
                        "img_size": 9,
                        "patch_size": 1,
                        "img_channels": 1,
                        "num_patches": 81,
                        "dim_patch": 4,
                        "n_classes": 10,
                        "use_class_conditioning": False,
                    },
                ),
            )
        )
        stack.enter_context(
            patch(
                "src.training.policy_runtime.build_dataloader",
                return_value=[(torch.zeros(2, 1, 9, 9), None)],
            )
        )
        stack.enter_context(patch("src.training.policy_runtime.Environment", _DummyEnv))
        stack.enter_context(
            patch("src.training.policy_runtime.instantiate", return_value=_DummyPolicy())
        )
        stack.enter_context(
            patch(
                "src.training.policy_runtime.apply_generator_trainable_scope",
                return_value=None,
            )
        )
        stack.enter_context(
            patch(
                "src.training.policy_runtime.collect_trainable_parameters",
                side_effect=lambda model: list(model.parameters()),
            )
        )
        stack.enter_context(patch("src.training.policy_runtime.setup_wandb", return_value=None))
        return stack

    def test_compile_requested_without_torch_compile_support_fails(self) -> None:
        cfg = self._base_cfg()
        cfg.trainer.compile_generator = True
        generator = _DummyGenerator()

        had_compile = hasattr(policy_runtime.torch, "compile")
        saved_compile = getattr(policy_runtime.torch, "compile", None)
        if had_compile:
            delattr(policy_runtime.torch, "compile")
        try:
            with self._patched_runtime(generator):
                with self.assertRaisesRegex(RuntimeError, "requires torch.compile support"):
                    policy_runtime.run_policy_training(cfg)
        finally:
            if had_compile:
                setattr(policy_runtime.torch, "compile", saved_compile)

    def test_missing_checkpoint_load_path_fails(self) -> None:
        cfg = self._base_cfg()
        cfg.trainer.checkpoint.load_path = "does_not_exist.ckpt"
        generator = _DummyGenerator()

        with self._patched_runtime(generator):
            with self.assertRaisesRegex(ValueError, "does not exist"):
                policy_runtime.run_policy_training(cfg)

    def test_checkpoint_missing_optimizer_state_fails(self) -> None:
        cfg = self._base_cfg()
        generator = _DummyGenerator()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "bad_checkpoint.pt"
            torch.save({"policy_state": {}, "step": 0}, ckpt_path)
            cfg.trainer.checkpoint.load_path = str(ckpt_path)

            with self._patched_runtime(generator):
                with self.assertRaisesRegex(ValueError, "missing 'optim_state'"):
                    policy_runtime.run_policy_training(cfg)

    def test_resolve_generator_given_ratio_resamples_for_per_group_batch_mismatch(self) -> None:
        policy_given_ratio = torch.tensor([0.1, 0.4], dtype=torch.float32)
        resampled = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32)

        with patch(
            "src.training.policy_runtime.sample_given_ratio_for_update",
            return_value=resampled,
        ) as sample_mock:
            resolved = policy_runtime._resolve_generator_given_ratio(
                policy_given_ratio=policy_given_ratio,
                given_ratio_cfg=[0.0, 1.0],
                sampling_mode="per_group",
                policy_batch_size=2,
                generator_batch_size=3,
                device=torch.device("cpu"),
            )

        self.assertIs(resolved, resampled)
        sample_mock.assert_called_once_with(
            [0.0, 1.0],
            sampling_mode="per_group",
            base_batch_size=3,
            device=torch.device("cpu"),
        )

    def test_resolve_generator_given_ratio_reuses_for_per_update(self) -> None:
        policy_given_ratio = 0.25

        with patch(
            "src.training.policy_runtime.sample_given_ratio_for_update"
        ) as sample_mock:
            resolved = policy_runtime._resolve_generator_given_ratio(
                policy_given_ratio=policy_given_ratio,
                given_ratio_cfg=[0.0, 1.0],
                sampling_mode="per_update",
                policy_batch_size=2,
                generator_batch_size=3,
                device=torch.device("cpu"),
            )

        self.assertEqual(resolved, policy_given_ratio)
        sample_mock.assert_not_called()

    def test_generator_dataloader_uses_batch_override_when_sizes_differ(self) -> None:
        cfg = self._base_cfg()
        cfg.trainer.batch_size = 2
        cfg.trainer.generator_batch_size = 3
        cfg.grpo.total_updates = 0
        generator = _DummyGenerator()
        build_calls: list[dict[str, object]] = []

        def _fake_build_dataloader(*_args, **kwargs):
            build_calls.append(dict(kwargs))
            return [(torch.zeros(2, 1, 9, 9), None)]

        with self._patched_runtime(generator):
            with patch(
                "src.training.policy_runtime.build_dataloader",
                side_effect=_fake_build_dataloader,
            ):
                policy_runtime.run_policy_training(cfg)

        self.assertGreaterEqual(len(build_calls), 2)
        self.assertNotIn("loader_batch_size_override", build_calls[0])
        self.assertEqual(build_calls[1].get("loader_batch_size_override"), 3)

    def test_thinking_mode_is_rejected_for_policy_training(self) -> None:
        cfg = self._base_cfg()
        generator = _DummyGenerator()

        with self._patched_runtime(generator):
            with patch(
                "src.training.policy_runtime.instantiate",
                return_value=_ThinkingPolicy(),
            ):
                with self.assertRaisesRegex(ValueError, "thinking_mode='none'"):
                    policy_runtime.run_policy_training(cfg)

    def test_env_base_config_does_not_include_terminate_on_invalid(self) -> None:
        cfg = OmegaConf.load("config/env/base.yaml")
        self.assertNotIn("terminate_on_invalid", cfg)


if __name__ == "__main__":
    unittest.main()
