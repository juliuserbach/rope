"""Strict config contracts for trainer orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from omegaconf import DictConfig, OmegaConf


def _to_plain_dict(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        return {}
    if OmegaConf.is_config(cfg):
        raw = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(raw, dict):
            raise TypeError("Expected mapping config")
        return dict(raw)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError("Expected mapping config")


def _validate_keys(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(mapping.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Unknown keys in {path}: {', '.join(sorted(unknown))}. "
            f"Allowed keys: {', '.join(sorted(allowed))}"
        )


@dataclass(frozen=True)
class PolicyEvaluationConfig:
    eval_only: bool
    interval: int
    sample_mode: str
    num_images: int
    eval_batch_size: int


@dataclass(frozen=True)
class GeneratorEvaluationConfig:
    interval: int
    log_image_interval: int
    num_eval_samples: int


def resolve_policy_evaluation_cfg(trainer_cfg: DictConfig) -> PolicyEvaluationConfig:
    cfg = _to_plain_dict(getattr(trainer_cfg, "evaluation", None))
    _validate_keys(
        cfg,
        {
            "eval_only",
            "interval",
            "sample_mode",
            "num_images",
            "eval_batch_size",
            # Shared generator fields tolerated in policy mode.
            "log_image_interval",
            "num_eval_samples",
        },
        "trainer.evaluation",
    )
    sample_mode = str(cfg.get("sample_mode", "greedy")).strip().lower()
    if sample_mode not in {"greedy", "sample"}:
        raise ValueError("trainer.evaluation.sample_mode must be 'greedy' or 'sample'.")

    return PolicyEvaluationConfig(
        eval_only=bool(cfg.get("eval_only", False)),
        interval=max(0, int(cfg.get("interval", 0))),
        sample_mode=sample_mode,
        num_images=max(
            1,
            int(cfg.get("num_images", int(getattr(trainer_cfg, "num_fid_eval_images", 10000)))),
        ),
        eval_batch_size=max(1, int(cfg.get("eval_batch_size", int(getattr(trainer_cfg, "batch_size", 1))))),
    )


def resolve_generator_evaluation_cfg(trainer_cfg: DictConfig) -> GeneratorEvaluationConfig:
    cfg = _to_plain_dict(getattr(trainer_cfg, "evaluation", None))
    _validate_keys(
        cfg,
        {"interval", "log_image_interval", "num_eval_samples"},
        "trainer.evaluation",
    )
    interval = max(0, int(cfg.get("interval", 0)))
    log_image_interval = int(cfg.get("log_image_interval", interval))
    if log_image_interval < 0:
        raise ValueError("trainer.evaluation.log_image_interval must be >= 0")
    return GeneratorEvaluationConfig(
        interval=interval,
        log_image_interval=log_image_interval,
        num_eval_samples=max(0, int(cfg.get("num_eval_samples", 4))),
    )
