"""Generator co-training update utilities."""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from typing import Any, Callable, Dict, Optional

import torch
from torch import nn

from src.env import Environment

def _supports_deterministic_loss(generator: nn.Module) -> bool:
    try:
        signature = inspect.signature(generator.train_step)
    except (TypeError, ValueError):
        return False
    return "deterministic_loss" in signature.parameters


def generator_update(
    generator: nn.Module,
    optimiser: torch.optim.Optimizer,
    trajectory: Dict[str, Any],
    *,
    env: Optional[Environment] = None,
    max_grad_norm: Optional[float] = None,
    generator_amp_context: Callable[[], Any] | None = None,
) -> Dict[str, float]:
    stats = {"generator_loss": 0.0, "updates": 0}
    if optimiser is None:
        return stats

    history_full = trajectory.get("history_full")
    history_idx_full = trajectory.get("history_idx_full")
    if history_full is None or history_idx_full is None:
        return stats

    history_mask_full = trajectory.get("history_mask_full")
    condition_full = trajectory.get("condition")
    init_state = trajectory.get("init_state", {})
    gt_patches = init_state.get("gt_patches")
    if gt_patches is None:
        return stats

    start_t_per_sample = trajectory.get("start_t_per_sample")
    if start_t_per_sample is not None:
        start_t_per_sample = start_t_per_sample.to(device=history_full.device, dtype=torch.long)

    if env is not None:
        group_size = int(getattr(env, "group_size", 1))
        if group_size > 1:
            if history_full.shape[0] % group_size == 0:
                keep = torch.arange(
                    0, history_full.shape[0], group_size, device=history_full.device
                )
                history_full = history_full.index_select(0, keep)
                history_idx_full = history_idx_full.index_select(0, keep)
                if history_mask_full is not None:
                    history_mask_full = history_mask_full.index_select(0, keep)
                if condition_full is not None:
                    condition_full = condition_full.index_select(0, keep)
                gt_patches = gt_patches.index_select(0, keep)
                if start_t_per_sample is not None:
                    start_t_per_sample = start_t_per_sample.index_select(0, keep)
            else:
                print(
                    "[Warning] Generator update batch size is not divisible by "
                    f"group_size={group_size}; skipping group downsampling."
                )

    device = history_full.device
    gt_patches = gt_patches.to(device=device)
    history_idx_full = history_idx_full.to(device=device)
    safe_query_idx = history_idx_full.clamp(min=0)
    dim_patch = gt_patches.shape[-1]
    target = torch.gather(
        gt_patches,
        dim=1,
        index=safe_query_idx.unsqueeze(-1).expand(-1, -1, dim_patch),
    )
    if not torch.isfinite(history_full).all():
        print("[Warning] Generator history contains non-finite values; skipping update.")
        return stats
    if not torch.isfinite(target).all():
        print("[Warning] Generator targets contain non-finite values; skipping update.")
        return stats

    if history_mask_full is None:
        loss_mask = torch.ones_like(history_idx_full, dtype=torch.bool, device=device)
    else:
        loss_mask = history_mask_full.to(device=device, dtype=torch.bool)
    if start_t_per_sample is None:
        start_t_per_sample = torch.full(
            (loss_mask.shape[0],),
            int(trajectory.get("start_t", 0)),
            device=device,
            dtype=torch.long,
        )
    given_prefix_mask = (
        torch.arange(loss_mask.shape[1], device=device)
        .unsqueeze(0)
        .lt(start_t_per_sample.unsqueeze(1))
    )
    loss_mask = loss_mask & ~given_prefix_mask

    train_step_kwargs = dict(
        history=history_full,
        history_idx=history_idx_full,
        query_idx=safe_query_idx,
        condition=condition_full,
        target=target,
        history_mask=history_mask_full,
        return_per_step=True,
        loss_mask=loss_mask,
    )

    base_generator = generator.module if hasattr(generator, "module") else generator
    if _supports_deterministic_loss(base_generator):
        train_step_kwargs["deterministic_loss"] = False
    context_factory = generator_amp_context or nullcontext
    forward_train_kwargs = dict(train_step_kwargs)
    forward_train_kwargs["return_train_loss"] = True
    with context_factory():
        try:
            loss_seq = generator(**forward_train_kwargs)
        except TypeError as exc:
            if "return_train_loss" not in str(exc):
                raise
            raise RuntimeError(
                "Generator forward must support `return_train_loss` for co-training updates. "
                "Unwrapped `train_step` fallback was removed to keep DDP gradient sync safe."
            ) from exc
    loss_seq = loss_seq.float()
    if not torch.isfinite(loss_seq).all():
        print("[Warning] Generator loss sequence is non-finite; skipping update.")
        return stats
    denom = loss_mask.to(dtype=loss_seq.dtype).sum().clamp_min(1.0)
    generator_loss = loss_seq.sum() / denom
    if not torch.isfinite(generator_loss).item():
        print("[Warning] Generator loss is non-finite; skipping update.")
        return stats

    optimiser.zero_grad(set_to_none=True)
    generator_loss.backward()
    if max_grad_norm is not None and max_grad_norm > 0:
        grad_norm = nn.utils.clip_grad_norm_(generator.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm).item():
            print("[Warning] Generator grad norm is non-finite; skipping update.")
            optimiser.zero_grad(set_to_none=True)
            return stats
    optimiser.step()
    stats["generator_loss"] = float(generator_loss.detach().item())
    stats["updates"] = 1
    return stats
