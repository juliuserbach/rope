"""Policy evaluation driver with explicit pre/metric/artifact/post phases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from src.vae import AutoencoderKL


def _evaluate_policy_metrics(*args: Any, **kwargs: Any) -> Dict[str, float]:
    from src.evaluation.policy_eval import evaluate_policy_metrics

    return evaluate_policy_metrics(*args, **kwargs)


@dataclass(frozen=True)
class PolicyEvaluationInputs:
    metrics_cfg: Dict[str, Any]
    eval_loader: Optional[DataLoader]
    device: torch.device
    num_eval_images: int
    sample_batch_size: int
    vae: Optional[AutoencoderKL]
    vae_scale_factor: float
    sample_mode: str
    real_dataset_path: Optional[str]
    fid_tmp_dir: Optional[str]
    fid_cache_root: Optional[str]
    fid_real_cache_name: Optional[str]
    fid_samples_find_deep: bool
    fid_distributed: bool
    given_sudoku_numbers: Optional[list[Any]]
    online_encoding: bool
    latent_mode: bool
    num_classes: Optional[int]
    accuracy_classifier_path: Optional[str]


class PolicyEvaluationDriver:
    """Runs policy evaluation through explicit phases."""

    def __init__(
        self,
        *,
        select_policy: Callable[[], torch.nn.Module],
        select_generator: Callable[[], torch.nn.Module],
        should_run_eval: bool,
        inputs: PolicyEvaluationInputs,
        artifact_hook: Optional[Callable[[torch.nn.Module, torch.nn.Module], None]] = None,
    ) -> None:
        self._select_policy = select_policy
        self._select_generator = select_generator
        self._should_run_eval = bool(should_run_eval)
        self._inputs = inputs
        self._artifact_hook = artifact_hook

    def run(self) -> tuple[torch.nn.Module, torch.nn.Module, Dict[str, float]]:
        # pre_eval
        eval_policy = self._select_policy()
        eval_generator = self._select_generator()

        # metric_eval
        metrics: Dict[str, float] = {}
        if self._inputs.metrics_cfg and self._should_run_eval:
            metrics = _evaluate_policy_metrics(
                eval_policy,
                eval_generator,
                eval_loader=self._inputs.eval_loader,
                metrics_cfg=self._inputs.metrics_cfg,
                device=self._inputs.device,
                num_eval_images=self._inputs.num_eval_images,
                sample_batch_size=self._inputs.sample_batch_size,
                vae=self._inputs.vae,
                vae_scale_factor=self._inputs.vae_scale_factor,
                sample_mode=self._inputs.sample_mode,
                real_dataset_path=self._inputs.real_dataset_path,
                fid_tmp_dir=self._inputs.fid_tmp_dir,
                fid_cache_root=self._inputs.fid_cache_root,
                fid_real_cache_name=self._inputs.fid_real_cache_name,
                fid_samples_find_deep=self._inputs.fid_samples_find_deep,
                fid_distributed=self._inputs.fid_distributed,
                given_sudoku_numbers=self._inputs.given_sudoku_numbers,
                online_encoding=self._inputs.online_encoding,
                latent_mode=self._inputs.latent_mode,
                num_classes=self._inputs.num_classes,
                accuracy_classifier_path=self._inputs.accuracy_classifier_path,
            )

        # artifact_eval
        if self._artifact_hook is not None:
            self._artifact_hook(eval_policy, eval_generator)

        # post_eval
        return eval_policy, eval_generator, metrics
