import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

from src.training.base_trainer import BaseTrainer


class _NoopTrainer(BaseTrainer):
    def _setup_components(self) -> None:  # pragma: no cover
        return None

    def _train_loop(self) -> None:  # pragma: no cover
        return None


class TestBaseTrainerStrictness(unittest.TestCase):
    def test_cuda_requested_but_unavailable_raises(self) -> None:
        cfg = OmegaConf.create(
            {
                "run": {"device": "cuda:0", "seed": 0},
                "trainer": {
                    "precision": "fp32",
                    "distributed_timeout_seconds": 30,
                    "checkpoint": {
                        "enabled": False,
                        "dir": "tmp",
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
                "logging": None,
            }
        )
        trainer = _NoopTrainer(cfg)
        trainer.state.distributed = False

        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA device requested"):
                trainer._setup_device()


if __name__ == "__main__":
    unittest.main()
