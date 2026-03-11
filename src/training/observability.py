"""Observability config contracts with strict parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Set

from omegaconf import DictConfig, OmegaConf

ALLOWED_GENERATOR_HOOKS: Set[str] = {
    "qualitative_rollout",
    "attention_heatmaps",
    "logprob_step_trace",
    "signal_noise_diag",
    "rollout_timing",
    "gradient_details",
    "diagnostics",
}

ALLOWED_POLICY_MODES: Set[str] = {"off", "metrics", "artifacts"}


def _to_plain_dict(cfg: Any, *, path: str) -> Dict[str, Any]:
    if cfg is None:
        raise ValueError(f"Missing required mapping at {path}.")
    if OmegaConf.is_config(cfg):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(resolved, dict):
            raise TypeError(f"{path} must resolve to a mapping.")
        return dict(resolved)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError(f"{path} must be a mapping.")


def _require_key(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return mapping[key]


def _validate_keys(mapping: Mapping[str, Any], allowed: Set[str], path: str) -> None:
    unknown = set(mapping.keys()) - set(allowed)
    if unknown:
        unknown_fmt = ", ".join(sorted(unknown))
        allowed_fmt = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unknown keys in {path}: {unknown_fmt}. Allowed keys: {allowed_fmt}"
        )


def _parse_positive_int(value: Any, path: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{path} must be >= 1.")
    return parsed


def _parse_non_negative_int(value: Any, path: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{path} must be >= 0.")
    return parsed


def _parse_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{path} must be a bool.")
    return value


def _parse_policy_mode(value: Any, *, path: str) -> str:
    mode = str(value).strip().lower()
    if mode not in ALLOWED_POLICY_MODES:
        allowed = ", ".join(sorted(ALLOWED_POLICY_MODES))
        raise ValueError(f"{path} must be one of: {allowed}.")
    return mode


def _parse_profile(value: Any, *, path: str) -> str:
    profile = str(value).strip().lower()
    if profile not in {"minimal", "research"}:
        raise ValueError(f"{path} must be 'minimal' or 'research'.")
    return profile


def _parse_hooks(value: Any, *, path: str) -> Set[str]:
    if isinstance(value, str):
        hooks = {value}
    elif isinstance(value, (list, tuple, set)):
        hooks = {str(item) for item in value}
    else:
        raise TypeError(f"{path} must be a string or list of strings.")
    unknown = hooks - ALLOWED_GENERATOR_HOOKS
    if unknown:
        unknown_fmt = ", ".join(sorted(unknown))
        allowed_fmt = ", ".join(sorted(ALLOWED_GENERATOR_HOOKS))
        raise ValueError(
            f"Unknown hooks in {path}: {unknown_fmt}. Allowed hooks: {allowed_fmt}"
        )
    return hooks


def _parse_policy_qualitative(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    path = "trainer.observability.qualitative"
    _validate_keys(
        cfg,
        {
            "interval",
            "num_samples",
            "sample_mode",
            "fps",
            "dir",
        },
        path,
    )
    interval = _parse_positive_int(_require_key(cfg, "interval", path), f"{path}.interval")
    num_samples = _parse_positive_int(
        _require_key(cfg, "num_samples", path), f"{path}.num_samples"
    )
    sample_mode = str(_require_key(cfg, "sample_mode", path)).strip().lower()
    if sample_mode not in {"greedy", "sample"}:
        raise ValueError(f"{path}.sample_mode must be 'greedy' or 'sample'.")
    fps = float(_require_key(cfg, "fps", path))
    if fps <= 0.0:
        raise ValueError(f"{path}.fps must be > 0.")
    out_dir = str(_require_key(cfg, "dir", path))
    return {
        "interval": interval,
        "num_samples": num_samples,
        "sample_mode": sample_mode,
        "fps": fps,
        "dir": out_dir,
    }


def _parse_policy_rollout_timing(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    path = "trainer.observability.rollout_timing"
    _validate_keys(cfg, {"interval"}, path)
    interval = _parse_positive_int(_require_key(cfg, "interval", path), f"{path}.interval")
    return {"interval": interval}


def _parse_generator_diagnostics(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    path = "trainer.observability.diagnostics"
    _validate_keys(
        cfg,
        {
            "all_ranks",
            "interval",
            "stall_trace_timeout_seconds",
        },
        path,
    )
    return {
        "all_ranks": _parse_bool(_require_key(cfg, "all_ranks", path), f"{path}.all_ranks"),
        "interval": _parse_positive_int(_require_key(cfg, "interval", path), f"{path}.interval"),
        "stall_trace_timeout_seconds": _parse_non_negative_int(
            _require_key(cfg, "stall_trace_timeout_seconds", path),
            f"{path}.stall_trace_timeout_seconds",
        ),
    }


def _parse_generator_artifacts(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    path = "trainer.observability.artifacts"
    _validate_keys(
        cfg,
        {
            "save_eval_samples_to_disk",
            "num_eval_samples",
        },
        path,
    )
    return {
        "save_eval_samples_to_disk": _parse_bool(
            _require_key(cfg, "save_eval_samples_to_disk", path),
            f"{path}.save_eval_samples_to_disk",
        ),
        "num_eval_samples": _parse_non_negative_int(
            _require_key(cfg, "num_eval_samples", path),
            f"{path}.num_eval_samples",
        ),
    }


@dataclass(frozen=True)
class PolicyObservability:
    mode: str
    interval: int
    qualitative: Dict[str, Any]
    rollout_timing: Dict[str, Any]

    def metrics_enabled(self) -> bool:
        return self.mode in {"metrics", "artifacts"}

    def artifacts_enabled(self) -> bool:
        return self.mode == "artifacts"

    def enabled(self, capability: str) -> bool:
        if capability == "rollout_timing":
            return self.metrics_enabled()
        if capability in {"attention_heatmaps", "policy_rollout_sequence"}:
            return self.artifacts_enabled()
        raise ValueError(f"Unknown policy observability capability '{capability}'.")


@dataclass(frozen=True)
class GeneratorObservability:
    profile: str
    hooks: Set[str]
    interval: int
    diagnostics: Dict[str, Any]
    artifacts: Dict[str, Any]

    def enabled(self, hook_name: str) -> bool:
        return hook_name in self.hooks


def resolve_policy_observability(trainer_cfg: DictConfig) -> PolicyObservability:
    cfg = _to_plain_dict(getattr(trainer_cfg, "observability", None), path="trainer.observability")
    allowed_top = {
        "mode",
        "interval",
        "qualitative",
        "rollout_timing",
        # inherited from trainer/base.yaml; must not be used in policy path
        "profile",
        "hooks",
        "diagnostics",
        "artifacts",
    }
    _validate_keys(cfg, allowed_top, "trainer.observability")
    for legacy_key in ("profile", "hooks", "diagnostics", "artifacts"):
        if legacy_key in cfg and cfg[legacy_key] is not None:
            raise ValueError(
                f"trainer.observability.{legacy_key} is unsupported in policy training. "
                "Use mode-driven policy observability only."
            )

    mode = _parse_policy_mode(
        _require_key(cfg, "mode", "trainer.observability"),
        path="trainer.observability.mode",
    )
    interval = _parse_positive_int(
        _require_key(cfg, "interval", "trainer.observability"),
        "trainer.observability.interval",
    )

    qualitative_cfg = _to_plain_dict(
        _require_key(cfg, "qualitative", "trainer.observability"),
        path="trainer.observability.qualitative",
    )
    rollout_timing_cfg = _to_plain_dict(
        _require_key(cfg, "rollout_timing", "trainer.observability"),
        path="trainer.observability.rollout_timing",
    )

    qualitative = _parse_policy_qualitative(qualitative_cfg)
    rollout_timing = _parse_policy_rollout_timing(rollout_timing_cfg)

    return PolicyObservability(
        mode=mode,
        interval=interval,
        qualitative=qualitative,
        rollout_timing=rollout_timing,
    )


def resolve_generator_observability(trainer_cfg: DictConfig) -> GeneratorObservability:
    cfg = _to_plain_dict(getattr(trainer_cfg, "observability", None), path="trainer.observability")
    allowed_top = {
        "profile",
        "hooks",
        "interval",
        "diagnostics",
        "artifacts",
    }
    _validate_keys(cfg, allowed_top, "trainer.observability")

    profile = _parse_profile(
        _require_key(cfg, "profile", "trainer.observability"),
        path="trainer.observability.profile",
    )
    hooks = _parse_hooks(
        _require_key(cfg, "hooks", "trainer.observability"),
        path="trainer.observability.hooks",
    )
    interval = _parse_positive_int(
        _require_key(cfg, "interval", "trainer.observability"),
        "trainer.observability.interval",
    )

    diagnostics_cfg = _to_plain_dict(
        _require_key(cfg, "diagnostics", "trainer.observability"),
        path="trainer.observability.diagnostics",
    )
    artifacts_cfg = _to_plain_dict(
        _require_key(cfg, "artifacts", "trainer.observability"),
        path="trainer.observability.artifacts",
    )

    diagnostics = _parse_generator_diagnostics(diagnostics_cfg)
    artifacts = _parse_generator_artifacts(artifacts_cfg)

    return GeneratorObservability(
        profile=profile,
        hooks=hooks,
        interval=interval,
        diagnostics=diagnostics,
        artifacts=artifacts,
    )
