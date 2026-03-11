"""Helpers for selecting trainable generator parameters."""

from __future__ import annotations

from typing import Iterable

import torch


def normalize_generator_trainable_scope(scope: str | None) -> str:
    normalized = str(scope or "all").strip().lower()
    if normalized not in {"all", "flow_head_only"}:
        raise ValueError(
            "trainer.generator_trainable_scope must be one of: 'all', 'flow_head_only'."
        )
    return normalized


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    return module.module if hasattr(module, "module") else module


def apply_generator_trainable_scope(
    generator: torch.nn.Module,
    *,
    scope: str,
) -> torch.nn.Module:
    """Apply trainable scope to a generator and return its unwrapped module."""
    normalized = normalize_generator_trainable_scope(scope)
    base = _unwrap(generator)

    if normalized == "all":
        for param in base.parameters():
            param.requires_grad_(True)
        # External MAR keeps a legacy diffloss module for compatibility. When
        # training with a flow head, diffloss is not used in the loss path and
        # must stay frozen to avoid DDP unused-parameter errors.
        if getattr(base, "head_type", None) in {"flowmatch", "meanflow"}:
            mar_module = getattr(base, "mar", None)
            diffloss_module = getattr(mar_module, "diffloss", None)
            if isinstance(diffloss_module, torch.nn.Module):
                for param in diffloss_module.parameters():
                    param.requires_grad_(False)
        return base

    for param in base.parameters():
        param.requires_grad_(False)

    flow_head = getattr(base, "flow_head", None)
    if not isinstance(flow_head, torch.nn.Module):
        raise ValueError(
            "trainer.generator_trainable_scope=flow_head_only requires generator.flow_head to be an nn.Module."
        )
    for param in flow_head.parameters():
        param.requires_grad_(True)
    return base


def collect_trainable_parameters(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return only parameters with ``requires_grad=True``."""
    return [param for param in module.parameters() if param.requires_grad]


def count_trainable_parameters(module: torch.nn.Module) -> int:
    return sum(int(param.numel()) for param in module.parameters() if param.requires_grad)


def iter_trainable_parameters(module: torch.nn.Module) -> Iterable[torch.nn.Parameter]:
    for param in module.parameters():
        if param.requires_grad:
            yield param
