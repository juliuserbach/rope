import unittest
from pathlib import Path

import torch

from src.training.generator_evaluation_driver import (
    GeneratorEvaluationDriver,
    GeneratorEvaluationInputs,
    GeneratorEvaluationPlan,
)


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, x):  # pragma: no cover
        return self.proj(x)


def _run_diag_stage(_step, _stage, fn, **_kwargs):
    return fn()


class TestGeneratorEvaluationDriver(unittest.TestCase):
    def _build_inputs(
        self,
        *,
        model: torch.nn.Module | None = None,
        include_model: bool = True,
        generator_eval_enabled: bool = False,
        vae_eval_enabled: bool = False,
    ) -> GeneratorEvaluationInputs:
        return GeneratorEvaluationInputs(
            model=(model if model is not None else _DummyModel()) if include_model else None,
            ema_model=None,
            vae=None,
            vae_ema_model=None,
            val_loader=None,
            vae_eval_loader=None,
            data_cfg=None,
            log_eval_given_numbers_cfg=None,
            device=torch.device("cpu"),
            samples_dir=Path("."),
            wandb_run=None,
            amp_context=torch.no_grad,
            num_patches=4,
            dim_patch=4,
            patch_size=2,
            img_size=4,
            num_classes=10,
            latent_mode=False,
            online_encoding=False,
            online_encoding_use_mode=False,
            vae_scale_factor=1.0,
            num_eval_images=1,
            num_fid_eval_images=1,
            eval_batch_size=1,
            num_vae_eval_images=1,
            num_rfid_eval_images=1,
            eval_metrics={},
            generator_eval_enabled=generator_eval_enabled,
            vae_eval_enabled=vae_eval_enabled,
            fid_reference_path=None,
            fid_tmp_dir=None,
            fid_cache_root=None,
            fid_real_cache_name=None,
            fid_samples_find_deep=False,
            fid_distributed=False,
            log_attention_heatmaps=False,
            save_eval_samples_to_disk=False,
            sudoku_evaluator=None,
            distributed=False,
            is_main_process=True,
            scheduler=None,
            scheduler_interval="step",
            scheduler_monitor=None,
            vae_eval_lpips_model=None,
            run_diag_stage=_run_diag_stage,
        )

    def test_noop_when_all_phases_disabled(self) -> None:
        driver = GeneratorEvaluationDriver(self._build_inputs())
        plan = GeneratorEvaluationPlan(
            should_eval=False,
            should_log_images=False,
            should_log_vae_images=False,
            phase_uses_generator=False,
            phase_trains_vae=False,
        )
        driver.run(
            global_step=1,
            plan=plan,
            images=torch.zeros(1, 3, 4, 4),
            reconstructions=None,
        )

    def test_generator_eval_requires_model(self) -> None:
        inputs = self._build_inputs(include_model=False, generator_eval_enabled=True)
        driver = GeneratorEvaluationDriver(inputs)
        plan = GeneratorEvaluationPlan(
            should_eval=True,
            should_log_images=False,
            should_log_vae_images=False,
            phase_uses_generator=True,
            phase_trains_vae=False,
        )
        with self.assertRaisesRegex(RuntimeError, "model is not initialized"):
            driver.run(
                global_step=1,
                plan=plan,
                images=torch.zeros(1, 3, 4, 4),
                reconstructions=None,
            )

if __name__ == "__main__":
    unittest.main()
