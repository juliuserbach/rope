"""Policy trainer checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from src.model_factory import build_generator_from_cfg


def load_pretrained_generator(
    checkpoint_path: Path,
    device: torch.device,
    freeze: bool,
    state_dict_key: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any], Any]:
    """Load generator weights + config from a policy bootstrap checkpoint."""
    payload = torch.load(checkpoint_path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must be a dictionary payload.")

    config = payload.get("config")
    if config is not None and "model" in config:
        model_cfg = config["model"]
    else:
        raise ValueError(
            "Checkpoint config is missing the 'model' section required for reconstruction."
        )
    generator, _ = build_generator_from_cfg(model_cfg, device=device)

    selected_key = state_dict_key
    if selected_key is None:
        if "model" in payload:
            selected_key = "model"
        elif "model_ema" in payload:
            selected_key = "model_ema"
        else:
            raise ValueError("Checkpoint is missing generator weights ('model' or 'model_ema').")
    if selected_key not in payload:
        raise ValueError(
            f"Requested state_dict key '{selected_key}' is missing in checkpoint. "
            f"Available keys: {sorted(payload.keys())}"
        )
    generator.load_state_dict(payload[selected_key])
    ema_state = payload.get("ema")

    if freeze:
        generator.requires_grad_(False)
        generator.eval()

    return generator, model_cfg, ema_state
