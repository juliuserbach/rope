"""Checkpoint management: save/load with interval, keep-last, save-best, and save-final."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig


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


class CheckpointManager:
    """Manages checkpoint saving with interval, keep-last, save-best, and save-final logic.

    The caller provides a ``payload_fn`` that returns the checkpoint dict.
    This class does not dictate payload keys — backward compatibility is
    maintained by the caller.
    """

    def __init__(self, cfg: Optional[DictConfig]) -> None:
        self.enabled = bool(cfg and cfg.get("enabled", True))
        if not self.enabled:
            return

        dir_cfg = cfg.get("dir", "checkpoints")
        self.directory = Path(to_absolute_path(str(dir_cfg))).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

        self.interval = int(cfg.get("interval", 0))
        self.keep_last = max(0, int(cfg.get("keep_last", 0)))
        self.save_best = bool(cfg.get("save_best", False))
        self.best_metric = cfg.get("best_metric", None)
        self.best_mode = str(cfg.get("best_mode", "max")).lower()
        if self.best_mode not in {"max", "min"}:
            raise ValueError("checkpoint.best_mode must be 'max' or 'min'.")
        save_final_cfg = cfg.get("save_final", cfg.get("save_on_exit", True))
        self.save_final_flag = bool(save_final_cfg)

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
            try:
                oldest.unlink()
            except OSError:
                pass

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
