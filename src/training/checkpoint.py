"""Checkpoint management: save/load with interval, keep-last, save-best, and save-final."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf


def _normalize_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Convert metric values to plain floats, skipping non-scalar tensors."""
    normalized: Dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                value = value.item()
            else:
                continue
        try:
            normalized[key] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


def _to_plain_cfg(cfg: DictConfig | Dict[str, Any] | None) -> Dict[str, Any]:
    if cfg is None:
        raise ValueError("trainer.checkpoint must be provided.")
    if OmegaConf.is_config(cfg):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(resolved, dict):
            raise TypeError("trainer.checkpoint must resolve to a mapping.")
        return dict(resolved)
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError("trainer.checkpoint must be a mapping.")


def _require(cfg: Dict[str, Any], key: str, path: str) -> Any:
    if key not in cfg:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return cfg[key]


class CheckpointManager:
    """Manages checkpoint saving with interval, keep-last, save-best, and save-final logic.

    The caller provides a ``payload_fn`` that returns the checkpoint dict.
    This class does not dictate payload keys — backward compatibility is
    maintained by the caller.
    """

    def __init__(self, cfg: Optional[DictConfig]) -> None:
        path = "trainer.checkpoint"
        cfg_dict = _to_plain_cfg(cfg)
        allowed = {
            "enabled",
            "dir",
            "interval",
            "keep_last",
            "save_best",
            "best_metric",
            "best_mode",
            "save_final",
            "load_path",
            "load_strict",
        }
        unknown = set(cfg_dict.keys()) - allowed
        if unknown:
            raise ValueError(
                f"Unknown keys in {path}: {', '.join(sorted(unknown))}. "
                f"Allowed keys: {', '.join(sorted(allowed))}"
            )

        enabled_value = _require(cfg_dict, "enabled", path)
        if not isinstance(enabled_value, bool):
            raise TypeError(f"{path}.enabled must be a bool.")
        self.enabled = enabled_value
        if not self.enabled:
            return

        dir_cfg = _require(cfg_dict, "dir", path)
        self.directory = Path(to_absolute_path(str(dir_cfg))).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

        self.interval = int(_require(cfg_dict, "interval", path))
        if self.interval < 0:
            raise ValueError("trainer.checkpoint.interval must be >= 0.")
        self.keep_last = int(_require(cfg_dict, "keep_last", path))
        if self.keep_last < 0:
            raise ValueError("trainer.checkpoint.keep_last must be >= 0.")

        save_best_value = _require(cfg_dict, "save_best", path)
        if not isinstance(save_best_value, bool):
            raise TypeError("trainer.checkpoint.save_best must be a bool.")
        self.save_best = save_best_value
        self.best_metric = _require(cfg_dict, "best_metric", path)
        if self.save_best and self.best_metric is None:
            raise ValueError(
                "trainer.checkpoint.best_metric must be set when save_best is true."
            )

        self.best_mode = str(_require(cfg_dict, "best_mode", path)).lower()
        if self.best_mode not in {"max", "min"}:
            raise ValueError("trainer.checkpoint.best_mode must be 'max' or 'min'.")

        save_final_value = _require(cfg_dict, "save_final", path)
        if not isinstance(save_final_value, bool):
            raise TypeError("trainer.checkpoint.save_final must be a bool.")
        self.save_final_flag = save_final_value

        self._saved_paths: List[Path] = []
        self._best_value: Optional[float] = None
        self._best_path: Optional[Path] = None

    def save_step(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Optional[Dict[str, Any]] = None,
        *,
        attach_metrics: bool = True,
    ) -> None:
        """Save a checkpoint at regular intervals, optionally tracking the best."""
        if not self.enabled:
            return

        normalized_metrics = _normalize_metrics(metrics or {}) if attach_metrics else {}
        payload: Optional[Dict[str, Any]] = None

        if self.interval > 0 and step % self.interval == 0:
            payload = payload_fn()
            path = self.directory / f"checkpoint_step_{step:06d}.pt"
            self._save(
                path,
                payload,
                normalized_metrics,
                attach_metrics=attach_metrics,
            )
            self._saved_paths.append(path)
            self._prune_old()

        self._maybe_save_best(
            step,
            payload_fn,
            payload,
            normalized_metrics,
            attach_metrics=attach_metrics,
        )

    def save_final(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Optional[Dict[str, Any]] = None,
        *,
        attach_metrics: bool = True,
    ) -> None:
        """Save a final checkpoint at the end of training."""
        if not (self.enabled and self.save_final_flag):
            return
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics or {}) if attach_metrics else {}
        final_path = self.directory / "checkpoint_final.pt"
        self._save(
            final_path,
            payload,
            normalized_metrics,
            attach_metrics=attach_metrics,
        )

    def save_to_path(
        self,
        path: Path,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Optional[Dict[str, Any]] = None,
        *,
        attach_metrics: bool = True,
    ) -> None:
        """Save a checkpoint to an explicit path."""
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics or {}) if attach_metrics else {}
        path = path.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(
            path,
            payload,
            normalized_metrics,
            attach_metrics=attach_metrics,
        )

    @staticmethod
    def load_checkpoint(
        path: Path,
        *,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, Any]:
        """Load a checkpoint payload from disk."""
        return torch.load(path, map_location=device)

    def _save(
        self,
        path: Path,
        payload: Dict[str, Any],
        metrics: Dict[str, float],
        *,
        attach_metrics: bool = True,
    ) -> None:
        payload_to_save = dict(payload)
        if attach_metrics:
            payload_to_save["metrics"] = metrics
        torch.save(payload_to_save, path)

    def _prune_old(self) -> None:
        if self.keep_last <= 0:
            return
        while len(self._saved_paths) > self.keep_last:
            oldest = self._saved_paths.pop(0)
            oldest.unlink()

    def _maybe_save_best(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        cached_payload: Optional[Dict[str, Any]],
        metrics: Dict[str, float],
        *,
        attach_metrics: bool = True,
    ) -> None:
        if not attach_metrics:
            return
        if not (self.enabled and self.save_best and self.best_metric):
            return
        if self.best_metric not in metrics:
            return

        current_value = metrics[self.best_metric]
        if self._best_value is None:
            is_better = True
        elif self.best_mode == "max":
            is_better = current_value > self._best_value
        else:
            is_better = current_value < self._best_value

        if not is_better:
            return

        self._best_value = current_value
        payload = cached_payload if cached_payload is not None else payload_fn()
        best_path = self.directory / "checkpoint_best.pt"
        self._save(best_path, payload, metrics)
        self._best_path = best_path
