"""Automatic mixed precision context helper."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable

import torch


def make_amp_context(device: torch.device, precision: str) -> Callable[[], Any]:
    """Return a context-manager factory for the requested precision."""
    precision = (precision or "fp32").lower()
    if device.type == "cuda" and precision in {"bf16", "bfloat16"}:
        return lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext
