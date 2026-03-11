"""Thin generator trainer orchestration wrapper."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from omegaconf import DictConfig

from .base_trainer import BaseTrainer
from .generator_runtime import run_generator_training


class GeneratorTrainer(BaseTrainer):
    """Generator trainer that delegates runtime logic to `generator_runtime`."""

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
    ) -> tuple[bool, int, int, int, bool, torch.device]:
        return (
            self.state.distributed,
            self.state.rank,
            self.state.world_size,
            self.state.local_rank,
            self.state.is_main_process,
            self.state.device,
        )

    def _train_loop(self) -> None:
        if self._train_fn is not None:
            self._train_fn(self.cfg)
            return
        run_generator_training(self.cfg, trainer=self)
