"""Weights & Biases initialisation helper."""

from __future__ import annotations

from typing import Any, Optional

import wandb
from omegaconf import DictConfig

WandbRun = Any


def setup_wandb(
    logging_cfg: DictConfig | None,
    resolved_cfg: dict[str, Any],
    *,
    is_main_process: bool = True,
    init_timeout: int = 240,
) -> Optional[WandbRun]:
    """Initialise a W&B run on the main process only.

    Args:
        logging_cfg: The ``cfg.logging`` Hydra config group.
        resolved_cfg: Fully-resolved config dict to attach to the run.
        is_main_process: Only rank-0 should initialise W&B.
        init_timeout: Seconds to wait for the W&B backend.
    """
    if logging_cfg is None or not is_main_process:
        return None

    init_kwargs: dict[str, Any] = {}
    if init_timeout > 0:
        init_kwargs["settings"] = {"init_timeout": init_timeout}
    for field in ("project", "entity", "mode", "group", "job_type", "name"):
        value = getattr(logging_cfg, field, None)
        if value:
            init_kwargs[field] = value
    tags = getattr(logging_cfg, "tags", None)
    if tags:
        init_kwargs["tags"] = list(tags)

    run = wandb.init(**init_kwargs)
    if run is not None:
        run.config.update(resolved_cfg, allow_val_change=True)
    return run
