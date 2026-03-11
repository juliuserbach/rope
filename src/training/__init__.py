"""Training infrastructure exports."""

from __future__ import annotations

from typing import Any

from .amp import make_amp_context
from .distributed import (
    average_gradients,
    barrier_if_distributed,
    init_distributed,
    is_rank0,
    reduce_tensor,
    unwrap_model,
)

__all__ = [
    "init_distributed",
    "reduce_tensor",
    "average_gradients",
    "unwrap_model",
    "is_rank0",
    "barrier_if_distributed",
    "make_amp_context",
    "configure_scheduler",
    "CheckpointManager",
    "select_model_for_eval",
    "load_ema_state",
    "set_seed",
    "build_loader_from_dataset",
    "maybe_make_distributed_sampler",
    "setup_wandb",
    "BaseTrainer",
    "GeneratorTrainer",
    "PolicyTrainer",
]


def __getattr__(name: str) -> Any:
    if name == "configure_scheduler":
        from .scheduling import configure_scheduler

        return configure_scheduler
    if name == "CheckpointManager":
        from .checkpoint import CheckpointManager

        return CheckpointManager
    if name == "select_model_for_eval":
        from .ema_helpers import select_model_for_eval

        return select_model_for_eval
    if name == "load_ema_state":
        from .ema_helpers import load_ema_state

        return load_ema_state
    if name == "set_seed":
        from .seed import set_seed

        return set_seed
    if name == "build_loader_from_dataset":
        from .dataloader import build_loader_from_dataset

        return build_loader_from_dataset
    if name == "maybe_make_distributed_sampler":
        from .dataloader import maybe_make_distributed_sampler

        return maybe_make_distributed_sampler
    if name == "setup_wandb":
        from .wandb_setup import setup_wandb

        return setup_wandb
    if name == "BaseTrainer":
        from .base_trainer import BaseTrainer

        return BaseTrainer
    if name == "GeneratorTrainer":
        from .generator_trainer import GeneratorTrainer

        return GeneratorTrainer
    if name == "PolicyTrainer":
        from .policy_trainer import PolicyTrainer

        return PolicyTrainer
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
