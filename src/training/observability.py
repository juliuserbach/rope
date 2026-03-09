"""Observability hook contracts and strict config parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Set

from omegaconf import DictConfig, OmegaConf

PROFILE_MINIMAL = "minimal"
PROFILE_RESEARCH = "research"

ALLOWED_HOOKS: Set[str] = {
    "qualitative_rollout",
    "attention_heatmaps",
    "logprob_step_trace",
    "signal_noise_diag",
    "rollout_timing",
    "gradient_details",
    "diagnostics",
}

PROFILE_DEFAULT_HOOKS: Dict[str, Set[str]] = {
    PROFILE_MINIMAL: set(),
    PROFILE_RESEARCH: {
        "qualitative_rollout",
        "attention_heatmaps",
        "signal_noise_diag",
        "rollout_timing",
        "diagnostics",
    },
}


@dataclass(frozen=True)
class PolicyObservability:
    profile: str
    hooks: Set[str]
    interval: int
    policy_viz_interval: int
    qualitative: Dict[str, Any]
    gradient_details: Dict[str, Any]
    signal_noise_diag: Dict[str, Any]
    rollout_timing: Dict[str, Any]
    logprob_step_trace: Dict[str, Any]

    def enabled(self, hook_name: str) -> bool:
        return hook_name in self.hooks


@dataclass(frozen=True)
class GeneratorObservability:
    profile: str
    hooks: Set[str]
    interval: int
    diagnostics: Dict[str, Any]
    artifacts: Dict[str, Any]

    def enabled(self, hook_name: str) -> bool:
        return hook_name in self.hooks


def _to_plain_dict(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        return {}
    if OmegaConf.is_config(cfg):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(resolved, dict):
            raise TypeError("observability config must resolve to a mapping")
        return dict(resolved)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError("observability config must be a mapping")


def _validate_keys(mapping: Mapping[str, Any], allowed: Set[str], path: str) -> None:
    unknown = set(mapping.keys()) - set(allowed)
    if unknown:
        unknown_fmt = ", ".join(sorted(unknown))
        allowed_fmt = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unknown keys in {path}: {unknown_fmt}. Allowed keys: {allowed_fmt}"
        )


def _resolve_hooks(profile: str, hook_values: Any) -> Set[str]:
    if profile not in PROFILE_DEFAULT_HOOKS:
        supported = ", ".join(sorted(PROFILE_DEFAULT_HOOKS.keys()))
        raise ValueError(f"Unsupported observability.profile '{profile}'. Supported: {supported}")

    hooks = set(PROFILE_DEFAULT_HOOKS[profile])
    if hook_values is None:
        return hooks

    if isinstance(hook_values, str):
        hooks.add(hook_values)
    elif isinstance(hook_values, (list, tuple, set)):
        hooks.update(str(item) for item in hook_values)
    else:
        raise TypeError("observability.hooks must be a string or list of strings")

    unknown = hooks - ALLOWED_HOOKS
    if unknown:
        unknown_fmt = ", ".join(sorted(unknown))
        allowed_fmt = ", ".join(sorted(ALLOWED_HOOKS))
        raise ValueError(
            f"Unknown observability hooks: {unknown_fmt}. Allowed hooks: {allowed_fmt}"
        )
    return hooks


def resolve_policy_observability(trainer_cfg: DictConfig) -> PolicyObservability:
    cfg = _to_plain_dict(getattr(trainer_cfg, "observability", None))
    allowed_top = {
        "profile",
        "hooks",
        "interval",
        "policy_viz_interval",
        "qualitative",
        "gradient_details",
        "signal_noise_diag",
        "rollout_timing",
        "logprob_step_trace",
        # Shared base trainer fields tolerated by policy parser.
        "diagnostics",
        "artifacts",
    }
    _validate_keys(cfg, allowed_top, "trainer.observability")

    profile = str(cfg.get("profile", PROFILE_MINIMAL)).strip().lower()
    hooks = _resolve_hooks(profile, cfg.get("hooks"))
    interval = max(1, int(cfg.get("interval", 50)))
    policy_viz_interval = max(1, int(cfg.get("policy_viz_interval", 100)))

    qualitative = dict(cfg.get("qualitative") or {})
    _validate_keys(
        qualitative,
        {
            "interval",
            "num_samples",
            "sample_mode",
            "fps",
            "log_policy_sequence",
            "log_policy_sequence_table",
            "highlight_rule_violations",
            "policy_sequence_max_steps",
            "dir",
        },
        "trainer.observability.qualitative",
    )

    gradient = dict(cfg.get("gradient_details") or {})
    _validate_keys(
        gradient,
        {
            "interval",
            "prefix",
            "log_histograms",
            "max_histograms",
            "per_parameter",
            "per_layer",
            "layer_keywords",
        },
        "trainer.observability.gradient_details",
    )

    signal_noise = dict(cfg.get("signal_noise_diag") or {})
    _validate_keys(
        signal_noise,
        {
            "interval",
            "batch_size",
            "num_actions",
            "num_samples",
            "step",
            "mode",
            "include_policy_action",
            "share_noise_across_actions",
        },
        "trainer.observability.signal_noise_diag",
    )

    rollout_timing = dict(cfg.get("rollout_timing") or {})
    _validate_keys(
        rollout_timing,
        {"interval"},
        "trainer.observability.rollout_timing",
    )

    logprob_trace = dict(cfg.get("logprob_step_trace") or {})
    _validate_keys(
        logprob_trace,
        {"interval"},
        "trainer.observability.logprob_step_trace",
    )

    return PolicyObservability(
        profile=profile,
        hooks=hooks,
        interval=interval,
        policy_viz_interval=policy_viz_interval,
        qualitative=qualitative,
        gradient_details=gradient,
        signal_noise_diag=signal_noise,
        rollout_timing=rollout_timing,
        logprob_step_trace=logprob_trace,
    )


def resolve_generator_observability(trainer_cfg: DictConfig) -> GeneratorObservability:
    cfg = _to_plain_dict(getattr(trainer_cfg, "observability", None))
    allowed_top = {
        "profile",
        "hooks",
        "interval",
        "diagnostics",
        "artifacts",
    }
    _validate_keys(cfg, allowed_top, "trainer.observability")

    profile = str(cfg.get("profile", PROFILE_MINIMAL)).strip().lower()
    hooks = _resolve_hooks(profile, cfg.get("hooks"))
    interval = max(1, int(cfg.get("interval", 50)))

    diagnostics = dict(cfg.get("diagnostics") or {})
    _validate_keys(
        diagnostics,
        {
            "all_ranks",
            "interval",
            "stall_trace_timeout_seconds",
        },
        "trainer.observability.diagnostics",
    )

    artifacts = dict(cfg.get("artifacts") or {})
    _validate_keys(
        artifacts,
        {
            "save_eval_samples_to_disk",
            "num_eval_samples",
        },
        "trainer.observability.artifacts",
    )

    return GeneratorObservability(
        profile=profile,
        hooks=hooks,
        interval=interval,
        diagnostics=diagnostics,
        artifacts=artifacts,
    )
