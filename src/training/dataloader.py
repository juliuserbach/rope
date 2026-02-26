"""Shared dataloader primitives for training entry points."""

from __future__ import annotations

from typing import Any, Optional

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def resolve_loader_kwargs(loader_cfg: Any, *, config_path: str) -> dict[str, Any]:
    """Resolve an optional loader config into a mutable kwargs dict."""
    cfg_dict = OmegaConf.to_container(loader_cfg, resolve=True) if loader_cfg is not None else {}
    if not isinstance(cfg_dict, dict):
        raise TypeError(f"{config_path} must resolve to a mapping.")
    return dict(cfg_dict)


def resolve_collate_fn(loader_kwargs: dict[str, Any]) -> None:
    """Instantiate collate_fn when specified as a Hydra target config."""
    collate_cfg = loader_kwargs.pop("collate_fn", None)
    if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
        collate_fn = instantiate(collate_cfg)
    else:
        collate_fn = collate_cfg
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn


def maybe_make_distributed_sampler(
    dataset: Any,
    *,
    distributed: bool,
    split: str,
    only_train_split: bool = True,
    world_size: int,
    rank: int,
    shuffle: bool,
    drop_last: bool,
    seed: Optional[int] = None,
) -> DistributedSampler | None:
    """Build a DistributedSampler when needed, otherwise return None."""
    if not distributed:
        return None
    if only_train_split and split != "train":
        return None
    if isinstance(dataset, torch.utils.data.IterableDataset):
        return None

    kwargs: dict[str, Any] = {
        "num_replicas": world_size,
        "rank": rank,
        "shuffle": shuffle,
        "drop_last": drop_last,
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    return DistributedSampler(dataset, **kwargs)


def build_loader_from_dataset(
    dataset: Any,
    loader_cfg: Any,
    *,
    config_path: str,
    default_batch_size: int,
    default_shuffle: bool,
    default_drop_last: bool,
    default_num_workers: int,
    default_pin_memory: bool,
    sampler: Optional[torch.utils.data.Sampler] = None,
    persistent_workers_default: Optional[bool] = None,
    prefetch_factor_default: Optional[int] = None,
) -> DataLoader:
    """Build a DataLoader from dataset + loader config with optional sampler wiring."""
    is_iterable_dataset = isinstance(dataset, torch.utils.data.IterableDataset)
    loader_kwargs = resolve_loader_kwargs(loader_cfg, config_path=config_path)
    batch_size = loader_kwargs.pop("batch_size", default_batch_size)
    shuffle = loader_kwargs.pop("shuffle", default_shuffle)
    drop_last = loader_kwargs.pop("drop_last", default_drop_last)
    num_workers = loader_kwargs.pop("num_workers", default_num_workers)
    pin_memory = loader_kwargs.pop("pin_memory", default_pin_memory)
    resolve_collate_fn(loader_kwargs)

    if is_iterable_dataset and "sampler" in loader_kwargs:
        raise ValueError("IterableDataset does not support an external sampler.")

    if sampler is not None:
        if is_iterable_dataset:
            raise ValueError("IterableDataset does not support an external sampler.")
        shuffle = False
        loader_kwargs["sampler"] = sampler
    elif is_iterable_dataset:
        loader_kwargs.pop("shuffle", None)

    resolved_workers = int(num_workers)
    if resolved_workers > 0:
        if persistent_workers_default is not None:
            loader_kwargs.setdefault("persistent_workers", persistent_workers_default)
        if prefetch_factor_default is not None:
            loader_kwargs.setdefault("prefetch_factor", prefetch_factor_default)

    if is_iterable_dataset:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            num_workers=resolved_workers,
            pin_memory=pin_memory,
            **loader_kwargs,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_kwargs,
    )
