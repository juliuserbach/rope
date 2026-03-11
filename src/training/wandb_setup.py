"""Weights & Biases initialisation helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import wandb
from omegaconf import DictConfig, OmegaConf

WandbRun = Any


def _to_plain_dict(logging_cfg: DictConfig) -> dict[str, Any]:
    resolved = OmegaConf.to_container(logging_cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("cfg.logging must resolve to a mapping.")
    return dict(resolved)


def _require(cfg: dict[str, Any], key: str, path: str) -> Any:
    if key not in cfg:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return cfg[key]


def _resolve_wandb_dir(logging_cfg: dict[str, Any]) -> Path:
    configured_dir = _require(logging_cfg, "dir", "cfg.logging")
    if configured_dir is None or str(configured_dir).strip() == "":
        raise ValueError("cfg.logging.dir must be a non-empty path.")
    return Path(str(configured_dir)).expanduser()


def setup_wandb(
    logging_cfg: DictConfig | None,
    resolved_cfg: dict[str, Any],
    *,
    is_main_process: bool = True,
) -> Optional[WandbRun]:
    """Initialise a W&B run on the main process only."""
    if logging_cfg is None or not is_main_process:
        return None

    cfg = _to_plain_dict(logging_cfg)
    allowed = {
        "name",
        "project",
        "entity",
        "mode",
        "group",
        "job_type",
        "tags",
        "dir",
        "init_timeout",
    }
    unknown = set(cfg.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Unknown keys in cfg.logging: {', '.join(sorted(unknown))}. "
            f"Allowed keys: {', '.join(sorted(allowed))}"
        )

    project = _require(cfg, "project", "cfg.logging")
    mode = _require(cfg, "mode", "cfg.logging")
    if project is None or str(project).strip() == "":
        raise ValueError("cfg.logging.project must be a non-empty string.")
    if mode is None or str(mode).strip() == "":
        raise ValueError("cfg.logging.mode must be a non-empty string.")

    init_kwargs: dict[str, Any] = {
        "project": str(project),
        "mode": str(mode),
    }
    for field in ("entity", "group", "job_type", "name"):
        if field in cfg and cfg[field] is not None:
            init_kwargs[field] = cfg[field]

    tags = cfg["tags"] if "tags" in cfg else None
    if tags is not None:
        if not isinstance(tags, (list, tuple)):
            raise TypeError("cfg.logging.tags must be a list/tuple when provided.")
        init_kwargs["tags"] = list(tags)

    if "init_timeout" in cfg and cfg["init_timeout"] is not None:
        init_timeout = int(cfg["init_timeout"])
        if init_timeout <= 0:
            raise ValueError("cfg.logging.init_timeout must be > 0 when provided.")
        init_kwargs["settings"] = {"init_timeout": init_timeout}

    wandb_dir = _resolve_wandb_dir(cfg)
    wandb_dir.mkdir(parents=True, exist_ok=True)
    init_kwargs["dir"] = str(wandb_dir)

    run = wandb.init(**init_kwargs)
    if run is not None:
        run.config.update(resolved_cfg, allow_val_change=True)
    return run
