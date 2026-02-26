"""Patch permutation and Sudoku-related config utilities."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from omegaconf import OmegaConf


def parameter_breakdown(
    module: torch.nn.Module,
    *,
    head_attr_names: tuple[str, ...] = (),
) -> dict[str, int]:
    """Return total/trainable parameter counts with an optional named head split."""
    seen_param_ids: set[int] = set()
    total = 0
    trainable = 0
    for param in module.parameters():
        param_id = id(param)
        if param_id in seen_param_ids:
            continue
        seen_param_ids.add(param_id)
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count

    head_param_ids: set[int] = set()
    for attr_name in head_attr_names:
        submodule = getattr(module, attr_name, None)
        if not isinstance(submodule, torch.nn.Module):
            continue
        for param in submodule.parameters():
            head_param_ids.add(id(param))

    head_total = 0
    head_trainable = 0
    if head_param_ids:
        seen_head_ids: set[int] = set()
        for param in module.parameters():
            param_id = id(param)
            if param_id not in head_param_ids or param_id in seen_head_ids:
                continue
            seen_head_ids.add(param_id)
            count = int(param.numel())
            head_total += count
            if param.requires_grad:
                head_trainable += count

    return {
        "total": total,
        "trainable": trainable,
        "head_total": head_total,
        "head_trainable": head_trainable,
        "non_head_total": total - head_total,
        "non_head_trainable": trainable - head_trainable,
    }


def sample_permutations(batch_size: int, num_patches: int, device: torch.device) -> torch.Tensor:
    """Return a batch of random permutations as LongTensor of shape (B, N)."""
    return torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=-1)


def gather_by_permutation(tensor: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Reorder ``tensor`` (B, N, D) according to per-example permutations (B, N)."""
    gather_index = permutation.unsqueeze(-1).expand(-1, -1, tensor.size(-1))
    return torch.gather(tensor, dim=1, index=gather_index)


def scatter_to_canonical(permuted: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Undo :func:`sample_permutations` by scattering permuted patches back to spatial order."""
    canonical = torch.empty_like(permuted)
    canonical.scatter_(1, permutation.unsqueeze(-1).expand_as(permuted), permuted)
    return canonical


def resolve_sudoku_given_numbers(data_cfg: Any) -> Any:
    """Resolve cfg.data.given_numbers to plain Python objects."""
    if data_cfg is None:
        return None
    given_numbers_cfg = data_cfg.get("given_numbers", None)
    if OmegaConf.is_config(given_numbers_cfg):
        return OmegaConf.to_object(given_numbers_cfg)
    return given_numbers_cfg


def resolve_log_eval_given_numbers(given_numbers: Any) -> int | None:
    """
    Resolve a single deterministic given-count for sample logging.

    Rules:
      - int -> use directly
      - [low, high] -> midpoint
      - list of specs -> use the last resolvable spec (usually hardest bucket)
    """

    def _resolve_single(spec: Any) -> int | None:
        if isinstance(spec, int):
            return max(0, min(int(spec), 81))
        if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
            if len(spec) < 2:
                return None
            try:
                low = int(spec[0])
                high = int(spec[1])
            except (TypeError, ValueError):
                return None
            if low > high:
                low, high = high, low
            return max(0, min((low + high) // 2, 81))
        return None

    resolved = _resolve_single(given_numbers)
    if resolved is not None:
        return resolved
    if isinstance(given_numbers, Sequence) and not isinstance(given_numbers, (str, bytes)):
        for entry in reversed(given_numbers):
            resolved = _resolve_single(entry)
            if resolved is not None:
                return resolved
    return None
