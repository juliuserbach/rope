"""Learning-rate scheduler configuration."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def configure_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: DictConfig | None,
) -> tuple[Any, str, str | None]:
    """
    Build a torch scheduler from a Hydra config.

    Returns the scheduler instance, its stepping interval ('step' or 'epoch'),
    and the metric key to monitor (if required).
    """
    if scheduler_cfg is None:
        return None, "step", None

    cfg_dict = OmegaConf.to_container(scheduler_cfg, resolve=True)
    if not isinstance(cfg_dict, dict):
        raise TypeError("cfg.optim.scheduler must resolve to a mapping.")

    scheduler_name = cfg_dict.get("name")
    if not scheduler_name:
        raise ValueError("cfg.optim.scheduler.name must be provided when configuring a scheduler.")

    scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_name, None)
    if scheduler_cls is None:
        raise ValueError(f"Unknown torch.optim.lr_scheduler '{scheduler_name}'.")

    args = cfg_dict.get("args") or []
    kwargs = cfg_dict.get("kwargs") or {}

    interval = str(cfg_dict.get("interval", "step")).lower()
    if interval not in {"step", "epoch"}:
        raise ValueError("cfg.optim.scheduler.interval must be 'step' or 'epoch'.")

    monitor = cfg_dict.get("monitor")
    scheduler = scheduler_cls(optimizer, *args, **kwargs)
    return scheduler, interval, monitor


def step_scheduler_on_epoch(
    scheduler: Any,
    interval: str,
    monitor: str | None,
    metrics: dict[str, float],
) -> None:
    """Step an epoch-based scheduler while checking that the monitored metric exists."""
    if scheduler is None or interval != "epoch":
        return

    if monitor is None:
        scheduler.step()
        return

    if monitor not in metrics:
        available = ", ".join(sorted(metrics))
        raise ValueError(
            f"Scheduler monitor '{monitor}' is not available. Supported metrics: {available or '[]'}."
        )

    scheduler.step(metrics[monitor])


def step_scheduler_on_step(scheduler: Any, interval: str) -> None:
    """Step a step-based scheduler."""
    if scheduler is not None and interval == "step":
        scheduler.step()
