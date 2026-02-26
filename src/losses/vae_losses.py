"""VAE loss components: KL divergence, LPIPS, and training-phase resolution."""

from __future__ import annotations

from typing import Any

import torch


def resolve_training_phase(
    training_mode: str,
    global_step: int,
    *,
    vae_pretrain_steps: int,
) -> str:
    """Resolve the effective step mode for the current global step."""
    if training_mode == "vae_then_joint":
        return "vae_only" if global_step <= vae_pretrain_steps else "joint"
    return training_mode


def maybe_build_lpips(
    *,
    weight: float,
    net: str,
    device: torch.device,
) -> torch.nn.Module | None:
    """Lazily construct LPIPS only when enabled by config."""
    if weight <= 0.0:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            "LPIPS loss requested (trainer.loss.lpips_weight > 0) but package 'lpips' "
            "is not installed."
        ) from exc
    module = lpips.LPIPS(net=net).to(device)
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return module


def compute_kl_loss(
    posterior: Any,
    *,
    free_bits: float = 0.0,
    normalize_by_spatial: bool = True,
) -> torch.Tensor:
    """Compute KL(q(z|x)||N(0,I)) from a DiagonalGaussianDistribution."""
    mean = posterior.mean
    logvar = posterior.logvar
    kl_map = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar)
    if free_bits > 0.0:
        kl_map = torch.clamp(kl_map, min=float(free_bits))
    kl_per_sample = kl_map.flatten(1).sum(dim=1)
    if normalize_by_spatial and kl_map.ndim >= 4:
        spatial = int(kl_map.shape[-2] * kl_map.shape[-1])
        if spatial > 0:
            kl_per_sample = kl_per_sample / float(spatial)
    return kl_per_sample.mean()


def compute_kl_beta(
    *,
    base_beta: float,
    step: int,
    warmup_steps: int,
    start_beta: float,
) -> float:
    """Linearly ramp KL beta from start_beta to base_beta over warmup_steps."""
    if warmup_steps <= 0:
        return float(base_beta)
    progress = min(max(float(step) / float(warmup_steps), 0.0), 1.0)
    return float(start_beta + (base_beta - start_beta) * progress)
