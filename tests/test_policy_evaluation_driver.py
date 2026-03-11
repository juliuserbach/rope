import unittest
from unittest.mock import patch

import torch

from src.training.policy_evaluation_driver import (
    PolicyEvaluationDriver,
    PolicyEvaluationInputs,
)


class _DummyModule(torch.nn.Module):
    def forward(self, x):  # pragma: no cover
        return x


class TestPolicyEvaluationDriver(unittest.TestCase):
    def _build_inputs(self) -> PolicyEvaluationInputs:
        return PolicyEvaluationInputs(
            metrics_cfg={},
            eval_loader=None,
            device=torch.device("cpu"),
            num_eval_images=8,
            sample_batch_size=4,
            vae=None,
            vae_scale_factor=1.0,
            sample_mode="greedy",
            real_dataset_path=None,
            fid_tmp_dir=None,
            fid_cache_root=None,
            fid_real_cache_name=None,
            fid_samples_find_deep=False,
            fid_distributed=False,
            given_sudoku_numbers=None,
            online_encoding=False,
            latent_mode=False,
            num_classes=None,
            accuracy_classifier_path=None,
        )

    def test_artifact_hook_runs(self) -> None:
        called = {"artifact": 0}

        def artifact_hook(_p, _g):
            called["artifact"] += 1

        driver = PolicyEvaluationDriver(
            select_policy=lambda: _DummyModule(),
            select_generator=lambda: _DummyModule(),
            should_run_eval=True,
            inputs=self._build_inputs(),
            artifact_hook=artifact_hook,
        )
        _, _, metrics = driver.run()
        self.assertEqual(metrics, {})
        self.assertEqual(called["artifact"], 1)

    def test_metrics_phase_respects_should_run(self) -> None:
        inputs = self._build_inputs()
        inputs = PolicyEvaluationInputs(**{**inputs.__dict__, "metrics_cfg": {"fid": True}})

        with patch("src.training.policy_evaluation_driver._evaluate_policy_metrics") as mocked:
            mocked.return_value = {"fid": 1.23}
            driver = PolicyEvaluationDriver(
                select_policy=lambda: _DummyModule(),
                select_generator=lambda: _DummyModule(),
                should_run_eval=False,
                inputs=inputs,
            )
            _, _, metrics = driver.run()
            self.assertEqual(metrics, {})
            mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
