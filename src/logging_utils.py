"""
Utilities for logging debugging information to Weights & Biases.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Dict

from torch import nn
import wandb

try:  # wandb typings are optional at runtime
    from wandb.sdk.wandb_run import Run as WandbRun
except Exception:  # pragma: no cover - fallback when wandb is missing
    WandbRun = Any


def _default_layer_keywords() -> tuple[str, ...]:
    return ("layers", "blocks", "decoder_blocks", "encoder_blocks", "stages")


def _detect_layer_name(name: str, keywords: Sequence[str]) -> Optional[str]:
    parts = name.split(".")
    for idx, token in enumerate(parts):
        if not token.isdigit():
            continue
        prev_token = parts[idx - 1] if idx > 0 else ""
        if keywords and prev_token not in keywords:
            continue
        return ".".join(parts[: idx + 1])
    return None


def log_gradients_to_wandb(
    model: nn.Module,
    wandb_run: Optional[WandbRun],
    *,
    step: Optional[int] = None,
    prefix: str = "gradients",
    log_histograms: bool = False,
    max_histograms: int = 4,
    per_parameter: bool = False,
    per_layer: bool = True,
    layer_keywords: Optional[Sequence[str]] = None,
) -> None:
    """
    Log gradient statistics for a model to Weights & Biases.

    Args:
        model: The nn.Module whose gradients should be inspected.
        wandb_run: Active wandb run; when ``None`` logging is skipped.
        step: Optional step value to align the logs with training updates.
        prefix: Path prefix for metrics (e.g. ``"gradients"`` -> ``gradients/layer``).
        log_histograms: If ``True`` log histograms for a subset of parameters.
        max_histograms: Caps how many per-parameter histograms are emitted.
        per_parameter: Emit metrics for each parameter individually (may be heavy).
        per_layer: Aggregate gradients for each detected layer/block (best-effort).
        layer_keywords: Optional whitelist of tokens preceding a numeric block index.
    """
    if wandb_run is None:
        return

    grad_metrics: dict[str, Any] = {}
    total_norm_sq = 0.0
    params_with_grad = 0
    histograms_logged = 0
    layer_stats: Dict[str, Dict[str, float]] = {}
    layer_keys = tuple(layer_keywords) if layer_keywords is not None else _default_layer_keywords()

    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue

        params_with_grad += 1
        grad_data = grad.detach()
        norm = float(grad_data.norm())
        max_abs = float(grad_data.abs().max())
        total_norm_sq += norm * norm

        if per_parameter:
            safe_name = name.replace(".", "/")
            grad_metrics[f"{prefix}/{safe_name}/norm"] = norm
            grad_metrics[f"{prefix}/{safe_name}/max_abs"] = max_abs

            if log_histograms and histograms_logged < max_histograms:
                grad_metrics[f"{prefix}/{safe_name}/hist"] = wandb.Histogram(
                    grad_data.float().cpu().view(-1)
                )
                histograms_logged += 1

        if per_layer:
            layer_name = _detect_layer_name(name, layer_keys)
            if layer_name is not None:
                stats = layer_stats.setdefault(layer_name, {"sum_norm_sq": 0.0, "max_abs": 0.0, "params": 0})
                stats["sum_norm_sq"] += norm * norm
                stats["params"] += 1
                stats["max_abs"] = max(stats["max_abs"], max_abs)

    grad_metrics[f"{prefix}/param_count"] = params_with_grad
    if params_with_grad > 0:
        total_norm = total_norm_sq ** 0.5
        grad_metrics[f"{prefix}/total_norm"] = total_norm
        grad_metrics[f"{prefix}/avg_norm"] = total_norm / params_with_grad
    else:
        grad_metrics[f"{prefix}/total_norm"] = 0.0
        grad_metrics[f"{prefix}/avg_norm"] = 0.0

    if per_layer:
        for layer_name, stats in layer_stats.items():
            safe_group = layer_name.replace(".", "/")
            group_norm = stats["sum_norm_sq"] ** 0.5
            grad_metrics[f"{prefix}/layers/{safe_group}/norm"] = group_norm
            grad_metrics[f"{prefix}/layers/{safe_group}/max_abs"] = stats["max_abs"]
            grad_metrics[f"{prefix}/layers/{safe_group}/param_count"] = stats["params"]

    wandb_run.log(grad_metrics, step=step)
