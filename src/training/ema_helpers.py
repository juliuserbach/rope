"""EMA model selection and checkpoint loading helpers."""

from __future__ import annotations

from typing import Any

import torch
from ema_pytorch import EMA

from .distributed import unwrap_model


def select_model_for_eval(
    training_model: torch.nn.Module, ema_wrapper: EMA | None
) -> torch.nn.Module:
    """Return the EMA model if available and initialised, otherwise unwrap the training model."""
    base_model = unwrap_model(training_model)
    if ema_wrapper is None:
        return base_model

    try:
        if hasattr(ema_wrapper, "initted") and not bool(ema_wrapper.initted.item()):
            return base_model
    except Exception:
        pass

    return ema_wrapper.ema_model


def load_ema_state(ema_wrapper: EMA | None, state: Any) -> None:
    """Load EMA weights from either the ema_pytorch format or the legacy custom wrapper."""
    if ema_wrapper is None or state is None:
        return

    try:
        ema_wrapper.load_state_dict(state, strict=False)
        ema_wrapper.initted.data.fill_(True)
        return
    except Exception:
        pass

    if isinstance(state, dict) and "model" in state:
        ema_wrapper.ema_model.load_state_dict(state["model"], strict=False)
        ema_wrapper.beta = float(state.get("decay", getattr(ema_wrapper, "beta", 0.0)))
        num_updates = state.get("num_updates")
        if num_updates is not None:
            ema_wrapper.step.data.copy_(torch.tensor(int(num_updates), device=ema_wrapper.step.device))
        ema_wrapper.initted.data.fill_(True)
