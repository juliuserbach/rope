import unittest

from omegaconf import OmegaConf

from src.training.config_validation import (
    resolve_generator_evaluation_cfg,
    resolve_policy_evaluation_cfg,
)
from src.training.observability import resolve_policy_observability


class TestObservabilityAndValidation(unittest.TestCase):
    def test_policy_observability_rejects_unknown_hook(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "observability": {
                    "profile": "minimal",
                    "hooks": ["unknown_hook"],
                }
            }
        )
        with self.assertRaises(ValueError):
            resolve_policy_observability(trainer_cfg)

    def test_policy_observability_rejects_unknown_key(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "observability": {
                    "profile": "minimal",
                    "hooks": [],
                    "not_allowed": True,
                }
            }
        )
        with self.assertRaises(ValueError):
            resolve_policy_observability(trainer_cfg)

    def test_policy_evaluation_rejects_invalid_mode(self) -> None:
        trainer_cfg = OmegaConf.create(
            {
                "batch_size": 8,
                "evaluation": {
                    "sample_mode": "invalid",
                },
            }
        )
        with self.assertRaises(ValueError):
            resolve_policy_evaluation_cfg(trainer_cfg)

    def test_generator_evaluation_defaults(self) -> None:
        trainer_cfg = OmegaConf.create({"evaluation": {}})
        parsed = resolve_generator_evaluation_cfg(trainer_cfg)
        self.assertEqual(parsed.interval, 0)
        self.assertEqual(parsed.log_image_interval, 0)
        self.assertEqual(parsed.num_eval_samples, 4)


if __name__ == "__main__":
    unittest.main()
