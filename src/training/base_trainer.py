"""Base trainer with shared setup/teardown infrastructure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from .amp import make_amp_context
from .checkpoint import CheckpointManager
from .distributed import init_distributed
from .seed import set_seed
from .wandb_setup import setup_wandb


@dataclass
class TrainerState:
    """Mutable training state passed through the loop."""
    global_step: int = 0
    current_epoch: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    distributed: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    is_main_process: bool = True


class BaseTrainer:
    """Shared training infrastructure for all trainers.

    Subclasses override :meth:`_setup_components` to build models, data loaders,
    optimizers, etc., and :meth:`_train_loop` to implement the training logic.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.state = TrainerState()
        self.wandb_run: Any = None
        self.ckpt_manager: Optional[CheckpointManager] = None
        self.amp_context: Callable[[], Any] = lambda: torch.no_grad()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Main entry point: setup -> train loop -> teardown."""
        self.setup()
        try:
            self._train_loop()
        finally:
            self.teardown()

    # ------------------------------------------------------------------
    # Setup / teardown
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Shared setup: distributed, seed, device, AMP, wandb, checkpoint manager."""
        self._setup_distributed()
        self._setup_seed()
        self._setup_device()
        self._setup_amp()
        self._setup_wandb()
        self._setup_checkpoint_manager()
        self._setup_components()

    def teardown(self) -> None:
        """Clean up wandb and distributed."""
        if self.wandb_run is not None:
            self.wandb_run.finish()
        if self.state.distributed and dist.is_initialized():
            dist.destroy_process_group()

    # ------------------------------------------------------------------
    # Setup helpers (can be overridden individually)
    # ------------------------------------------------------------------

    def _setup_distributed(self) -> None:
        dist_timeout = int(getattr(self.cfg.trainer, "distributed_timeout_seconds", 7200))
        distributed, rank, world_size, local_rank = init_distributed(
            timeout_seconds=dist_timeout,
        )
        self.state.distributed = distributed
        self.state.rank = rank
        self.state.world_size = world_size
        self.state.local_rank = local_rank
        self.state.is_main_process = rank == 0

    def _setup_seed(self) -> None:
        seed = getattr(getattr(self.cfg, "run", None), "seed", None)
        if seed is not None:
            set_seed(int(seed) + self.state.rank)

    def _setup_device(self) -> None:
        requested_device = str(getattr(self.cfg, "device", "cuda"))
        if self.state.distributed and torch.cuda.is_available():
            visible_cuda_devices = torch.cuda.device_count()
            local_cuda_index = self.state.local_rank % max(visible_cuda_devices, 1)
            torch.cuda.set_device(local_cuda_index)
            self.state.device = torch.device("cuda", local_cuda_index)
        elif requested_device.startswith("cuda"):
            if torch.cuda.is_available():
                self.state.device = torch.device(requested_device)
            else:
                self.state.device = torch.device("cpu")
        else:
            self.state.device = torch.device(requested_device)

    def _setup_amp(self) -> None:
        precision = str(getattr(self.cfg.trainer, "precision", "fp32")).lower()
        self.amp_context = make_amp_context(self.state.device, precision)

    def _setup_wandb(self) -> None:
        if self.cfg.logging is not None:
            resolved_cfg = OmegaConf.to_container(self.cfg, resolve=True)
            self.wandb_run = setup_wandb(
                self.cfg.logging,
                resolved_cfg,
                is_main_process=self.state.is_main_process,
            )

    def _setup_checkpoint_manager(self) -> None:
        checkpoint_cfg = None
        if isinstance(self.cfg.trainer, DictConfig) and "checkpoint" in self.cfg.trainer:
            checkpoint_cfg = self.cfg.trainer.checkpoint
        self.ckpt_manager = CheckpointManager(checkpoint_cfg)

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def _setup_components(self) -> None:
        """Override to build models, dataloaders, optimizers, etc."""

    def _train_loop(self) -> None:
        """Override to implement the training loop."""
        raise NotImplementedError
