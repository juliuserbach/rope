"""Strict config contracts for trainer orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

from omegaconf import DictConfig, OmegaConf


def _to_plain_dict(cfg: Any, *, path: str) -> Dict[str, Any]:
    if cfg is None:
        raise ValueError(f"Missing required mapping at {path}.")
    if OmegaConf.is_config(cfg):
        raw = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(raw, dict):
            raise TypeError(f"{path} must resolve to a mapping.")
        return dict(raw)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError(f"{path} must be a mapping.")


def _validate_keys(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(mapping.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Unknown keys in {path}: {', '.join(sorted(unknown))}. "
            f"Allowed keys: {', '.join(sorted(allowed))}"
        )


def _require_key(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return mapping[key]


def _parse_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{path} must be a bool.")
    return value


def _parse_non_negative_int(value: Any, path: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{path} must be >= 0.")
    return parsed


def _parse_positive_int(value: Any, path: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{path} must be >= 1.")
    return parsed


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
    cfg = _to_plain_dict(getattr(trainer_cfg, "evaluation", None), path="trainer.evaluation")
    path = "trainer.evaluation"
    _validate_keys(
        cfg,
        {
            "eval_only",
            "interval",
            "sample_mode",
            "num_images",
            "eval_batch_size",
            # inherited from trainer/base.yaml; must stay null in policy path
            "log_image_interval",
            "num_eval_samples",
        },
        path,
    )
    for legacy_key in ("log_image_interval", "num_eval_samples"):
        if legacy_key in cfg and cfg[legacy_key] is not None:
            raise ValueError(
                f"trainer.evaluation.{legacy_key} is unsupported in policy training."
            )

    sample_mode = str(_require_key(cfg, "sample_mode", path)).strip().lower()
    if sample_mode not in {"greedy", "sample"}:
        raise ValueError("trainer.evaluation.sample_mode must be 'greedy' or 'sample'.")

    return PolicyEvaluationConfig(
        eval_only=_parse_bool(_require_key(cfg, "eval_only", path), f"{path}.eval_only"),
        interval=_parse_non_negative_int(_require_key(cfg, "interval", path), f"{path}.interval"),
        sample_mode=sample_mode,
        num_images=_parse_positive_int(_require_key(cfg, "num_images", path), f"{path}.num_images"),
        eval_batch_size=_parse_positive_int(
            _require_key(cfg, "eval_batch_size", path), f"{path}.eval_batch_size"
        ),
    )


def resolve_generator_evaluation_cfg(trainer_cfg: DictConfig) -> GeneratorEvaluationConfig:
    cfg = _to_plain_dict(getattr(trainer_cfg, "evaluation", None), path="trainer.evaluation")
    path = "trainer.evaluation"
    _validate_keys(
        cfg,
        {"interval", "log_image_interval", "num_eval_samples"},
        path,
    )

    interval = _parse_non_negative_int(_require_key(cfg, "interval", path), f"{path}.interval")
    log_image_interval = _parse_non_negative_int(
        _require_key(cfg, "log_image_interval", path), f"{path}.log_image_interval"
    )
    return GeneratorEvaluationConfig(
        interval=interval,
        log_image_interval=log_image_interval,
        num_eval_samples=_parse_non_negative_int(
            _require_key(cfg, "num_eval_samples", path),
            f"{path}.num_eval_samples",
        ),
    )
