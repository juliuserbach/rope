"""Policy rollout helpers."""

from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
from torch import Tensor, nn

from src.env import Environment


def normalize_given_ratio_sampling_mode(mode: Any) -> str:
    normalized = str(mode or "per_update").strip().lower()
    if normalized not in {"per_update", "per_group"}:
        raise ValueError(
            "env.given_ratio_sampling must be one of: 'per_update', 'per_group'."
        )
    return normalized


def sample_given_ratio_for_update(
    given_ratio_cfg: Any,
    *,
    sampling_mode: str,
    base_batch_size: int,
    device: torch.device,
) -> float | Tensor:
    """Sample the given-ratio input for one update."""

    def _sample_from_range(low: float, high: float) -> float | Tensor:
        low_f = float(low)
        high_f = float(high)
        if high_f < low_f:
            low_f, high_f = high_f, low_f
        if sampling_mode == "per_group":
            if low_f == high_f:
                return torch.full(
                    (base_batch_size,),
                    low_f,
                    device=device,
                    dtype=torch.float32,
                )
            return torch.empty(base_batch_size, device=device, dtype=torch.float32).uniform_(
                low_f, high_f
            )
        if low_f == high_f:
            return low_f
        return random.uniform(low_f, high_f)

    def _sample_from_values(values: list[float]) -> float | Tensor:
        if len(values) == 1:
            single = float(values[0])
            if sampling_mode == "per_group":
                return torch.full(
                    (base_batch_size,),
                    single,
                    device=device,
                    dtype=torch.float32,
                )
            return single
        if sampling_mode == "per_group":
            choices = torch.tensor(values, device=device, dtype=torch.float32)
            idx = torch.randint(
                low=0,
                high=len(values),
                size=(base_batch_size,),
                device=device,
            )
            return choices[idx]
        return float(random.choice(values))

    if given_ratio_cfg is None:
        if sampling_mode == "per_group":
            return torch.rand(base_batch_size, device=device, dtype=torch.float32)
        return random.random()

    if isinstance(given_ratio_cfg, (int, float)):
        return _sample_from_range(float(given_ratio_cfg), float(given_ratio_cfg))

    if isinstance(given_ratio_cfg, (list, tuple)):
        values = [float(v) for v in given_ratio_cfg]
        if len(values) == 0:
            raise ValueError("env.given_ratio list/tuple must not be empty.")
        if len(values) == 2:
            return _sample_from_range(values[0], values[1])
        return _sample_from_values(values)

    raise TypeError(
        "env.given_ratio must be null, a scalar, or a list/tuple of numeric values."
    )


def ensure_policy_candidate_mask(mask: Tensor, done_mask: Optional[Tensor]) -> Tensor:
    """Ensure planner input stays valid for done rows."""
    mask_bool = mask.to(torch.bool)
    if done_mask is None:
        return mask_bool
    done_bool = done_mask.to(device=mask_bool.device, dtype=torch.bool)
    if not bool(done_bool.any()):
        return mask_bool
    no_actions = ~mask_bool.any(dim=1)
    force_rows = done_bool & no_actions
    if not bool(force_rows.any()):
        return mask_bool
    safe_mask = mask_bool.clone()
    safe_mask[force_rows, 0] = True
    return safe_mask


def prefix_history_rows(history_mask: Optional[Tensor]) -> Optional[Tensor]:
    """Return per-row mask for prefix-packed history rows."""
    if history_mask is None:
        return None
    mask_bool = history_mask.to(torch.bool)
    if mask_bool.ndim != 2 or mask_bool.shape[1] <= 1:
        return torch.ones(mask_bool.shape[0], device=mask_bool.device, dtype=torch.bool)
    non_prefix = ((~mask_bool[:, :-1]) & mask_bool[:, 1:]).any(dim=1)
    return ~non_prefix


@contextmanager
def swap_env_generator(env: Environment, generator: nn.Module) -> Iterator[None]:
    original = env.generator
    env.generator = generator
    try:
        yield
    finally:
        env.generator = original
