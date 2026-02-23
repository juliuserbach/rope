"""Thin generator trainer wrapper for entrypoint delegation."""

from __future__ import annotations

from typing import Callable

from omegaconf import DictConfig


class GeneratorTrainer:
    """Wrap a generator training callable behind a trainer-like interface."""

    def __init__(
        self,
        cfg: DictConfig,
        *,
        train_fn: Callable[[DictConfig], None],
    ) -> None:
        self.cfg = cfg
        self._train_fn = train_fn

    def train(self) -> None:
        self._train_fn(self.cfg)
