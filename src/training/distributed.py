"""Distributed training utilities: process group init, tensor reduction, model unwrapping."""

from __future__ import annotations

import datetime
import os
from typing import Any, Iterable, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def init_distributed(timeout_seconds: Optional[int] = None) -> tuple[bool, int, int, int]:
    """
    Initialise torch.distributed if the launch environment defines a multi-process world.

    Returns:
        (is_distributed, global_rank, world_size, local_rank)
    """
    if not dist.is_available():
        return False, 0, 1, 0

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, int(os.environ.get("LOCAL_RANK", "0"))

    if dist.is_initialized():
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(torch.cuda.device_count(), 1))))
        return True, rank, dist.get_world_size(), local_rank

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(torch.cuda.device_count(), 1))))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    init_kwargs: dict[str, Any] = {"backend": backend}
    if timeout_seconds is not None and int(timeout_seconds) > 0:
        init_kwargs["timeout"] = datetime.timedelta(seconds=int(timeout_seconds))
    dist.init_process_group(**init_kwargs)
    return True, rank, world_size, local_rank


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """Average a tensor across all distributed workers."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= world_size
    return reduced


def average_gradients(parameters: Iterable[torch.nn.Parameter], world_size: int) -> None:
    """All-reduce gradients in-place across distributed workers."""
    if world_size <= 1 or not dist.is_available() or not dist.is_initialized():
        return
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        grad /= world_size


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module when wrapped with DistributedDataParallel."""
    if isinstance(model, DDP):
        return model.module
    return model.module if hasattr(model, "module") else model


def is_rank0(rank: int) -> bool:
    """Check if this is the main process."""
    return rank == 0


def barrier_if_distributed(device: Optional[torch.device] = None) -> None:
    """Block until all distributed workers reach this point.

    For NCCL, pass an explicit device id to avoid ambiguous rank->GPU mapping.
    """
    if not dist.is_available() or not dist.is_initialized():
        return

    if dist.get_backend() == "nccl":
        if device is not None and device.type == "cuda":
            device_index = device.index
        elif torch.cuda.is_available():
            device_index = torch.cuda.current_device()
        else:
            device_index = None

        if device_index is not None:
            dist.barrier(device_ids=[int(device_index)])
            return

    dist.barrier()
