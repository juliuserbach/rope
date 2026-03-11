import unittest

from omegaconf import OmegaConf

from src.training.config_validation import (
    resolve_generator_evaluation_cfg,
    resolve_policy_evaluation_cfg,
)
from src.training.observability import resolve_policy_observability


class TestObservabilityAndValidation(unittest.TestCase):
    def _policy_obs_cfg(self, mode: str) -> object:
        return OmegaConf.create(
            {
                "observability": {
                    "mode": mode,
                    "interval": 10,
                    "qualitative": {
                        "interval": 20,
                        "num_samples": 1,
                        "sample_mode": "greedy",
                        "fps": 4.0,
                        "dir": "out/qual",
                    },
                    "rollout_timing": {"interval": 5},
                }
            }
        )

    def test_policy_observability_mode_off(self) -> None:
        parsed = resolve_policy_observability(self._policy_obs_cfg("off"))
        self.assertFalse(parsed.enabled("rollout_timing"))
        self.assertFalse(parsed.enabled("attention_heatmaps"))
        self.assertFalse(parsed.enabled("policy_rollout_sequence"))

    def test_policy_observability_mode_metrics(self) -> None:
        parsed = resolve_policy_observability(self._policy_obs_cfg("metrics"))
        self.assertTrue(parsed.enabled("rollout_timing"))
        self.assertFalse(parsed.enabled("attention_heatmaps"))
        self.assertFalse(parsed.enabled("policy_rollout_sequence"))

    def test_policy_observability_mode_artifacts(self) -> None:
        parsed = resolve_policy_observability(self._policy_obs_cfg("artifacts"))
        self.assertTrue(parsed.enabled("rollout_timing"))
        self.assertTrue(parsed.enabled("attention_heatmaps"))
        self.assertTrue(parsed.enabled("policy_rollout_sequence"))

    def test_policy_observability_rejects_invalid_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "trainer.observability.mode"):
            resolve_policy_observability(self._policy_obs_cfg("invalid"))

    def test_policy_observability_rejects_legacy_hook_keys(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "observability": {
                    "mode": "metrics",
                    "interval": 10,
                    "hooks": ["qualitative_rollout"],
                    "qualitative": {
                        "interval": 20,
                        "num_samples": 1,
                        "sample_mode": "greedy",
                        "fps": 4.0,
                        "dir": "out/qual",
                    },
                    "rollout_timing": {"interval": 5},
                }
            }
        )
        with self.assertRaisesRegex(ValueError, "unsupported in policy training"):
            resolve_policy_observability(trainer_cfg)

    def test_policy_observability_allows_legacy_keys_when_null(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "observability": {
                    "mode": "metrics",
                    "interval": 10,
                    "profile": None,
                    "hooks": None,
                    "diagnostics": None,
                    "artifacts": None,
                    "qualitative": {
                        "interval": 20,
                        "num_samples": 1,
                        "sample_mode": "greedy",
                        "fps": 4.0,
                        "dir": "out/qual",
                    },
                    "rollout_timing": {"interval": 5},
                }
            }
        )
        parsed = resolve_policy_observability(trainer_cfg)
        self.assertEqual(parsed.mode, "metrics")

    def test_policy_evaluation_missing_required_keys(self) -> None:
        trainer_cfg = OmegaConf.create({"evaluation": {"sample_mode": "greedy"}})
        with self.assertRaisesRegex(ValueError, "Missing required key 'eval_only'"):
            resolve_policy_evaluation_cfg(trainer_cfg)

    def test_policy_evaluation_invalid_sample_mode(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "evaluation": {
                    "eval_only": False,
                    "interval": 0,
                    "sample_mode": "beam",
                    "num_images": 16,
                    "eval_batch_size": 8,
                }
            }
        )
        with self.assertRaisesRegex(ValueError, "sample_mode"):
            resolve_policy_evaluation_cfg(trainer_cfg)

    def test_policy_evaluation_rejects_generator_only_keys_when_non_null(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "evaluation": {
                    "eval_only": False,
                    "interval": 0,
                    "sample_mode": "greedy",
                    "num_images": 16,
                    "eval_batch_size": 8,
                    "log_image_interval": 10,
                    "num_eval_samples": None,
                }
            }
        )
        with self.assertRaisesRegex(ValueError, "unsupported in policy training"):
            resolve_policy_evaluation_cfg(trainer_cfg)

    def test_generator_evaluation_requires_all_keys(self) -> None:
        trainer_cfg = OmegaConf.create({"evaluation": {"interval": 0}})
        with self.assertRaisesRegex(ValueError, "Missing required key 'log_image_interval'"):
            resolve_generator_evaluation_cfg(trainer_cfg)


if __name__ == "__main__":
    unittest.main()
