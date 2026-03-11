"""Thin policy trainer orchestration wrapper."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from omegaconf import DictConfig

from .base_trainer import BaseTrainer
from .policy_runtime import run_policy_training


class PolicyTrainer(BaseTrainer):
    """Policy trainer that delegates runtime logic to `policy_runtime`."""

    def __init__(
        self,
        cfg: DictConfig,
        *,
        train_fn: Optional[Callable[[DictConfig], None]] = None,
    ) -> None:
        super().__init__(cfg)
        self._train_fn = train_fn

    def _setup_components(self) -> None:
        # Runtime module performs component setup.
        return None

    def _runtime_values(
        self,
    ) -> tuple[bool, int, int, int, torch.device]:
        return (
            self.state.distributed,
            self.state.rank,
            self.state.world_size,
            self.state.local_rank,
            self.state.device,
        )

    def _train_loop(self) -> None:
        if self._train_fn is not None:
            self._train_fn(self.cfg)
            return
        run_policy_training(self.cfg, trainer=self)
