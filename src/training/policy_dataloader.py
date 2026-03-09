"""Policy training dataloader construction helpers."""

from __future__ import annotations

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from data.dataset_wrappers import OverfitSingleSampleDataset

from .dataloader import build_loader_from_dataset, maybe_make_distributed_sampler


def build_dataloader(
    data_cfg: DictConfig,
    image_size: int,
    img_channels: int,
    batch_size: int,
    num_workers: int,
    loader_batch_size_override: int | None = None,
    split: str = "train",
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """Build a dataloader from canonical Hydra split config only."""
    split_cfg = OmegaConf.select(data_cfg, split, default=None)
    overfit_cfg = OmegaConf.select(data_cfg, "overfit", default=None)
    overfit_enabled = bool(
        overfit_cfg is not None and bool(getattr(overfit_cfg, "enabled", False))
    )
    overfit_splits: list[str] = ["train"]
    if overfit_cfg is not None:
        splits_value = getattr(overfit_cfg, "splits", None)
        if splits_value is not None:
            if isinstance(splits_value, str):
                overfit_splits = [splits_value]
            elif isinstance(splits_value, (list, tuple)):
                overfit_splits = [str(item) for item in splits_value]
            else:
                overfit_splits = [str(splits_value)]

    if not isinstance(split_cfg, DictConfig) or "dataset" not in split_cfg:
        raise ValueError(
            f"cfg.data.{split}.dataset must be provided (legacy root/data_root configs are no longer supported)."
        )

    dataset = instantiate(split_cfg.dataset)
    loader_cfg = getattr(split_cfg, "loader", None)
    if loader_batch_size_override is not None:
        loader_cfg_dict = (
            OmegaConf.to_container(loader_cfg, resolve=True)
            if loader_cfg is not None
            else {}
        )
        if not isinstance(loader_cfg_dict, dict):
            raise TypeError(f"cfg.data.{split}.loader must resolve to a mapping.")
        loader_cfg_dict["batch_size"] = int(loader_batch_size_override)
        loader_cfg = OmegaConf.create(loader_cfg_dict)
    if overfit_enabled and split in overfit_splits:
        min_length = batch_size
        if distributed and split == "train":
            min_length = batch_size * max(1, world_size)
        length = int(getattr(overfit_cfg, "length", 100_000))
        length = max(length, min_length)
        dataset = OverfitSingleSampleDataset(
            dataset,
            index=int(getattr(overfit_cfg, "index", 0)),
            length=length,
            cache=bool(getattr(overfit_cfg, "cache", True)),
            clone=bool(getattr(overfit_cfg, "clone", True)),
        )
    sampler = maybe_make_distributed_sampler(
        dataset,
        distributed=distributed,
        split=split,
        world_size=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )
    return build_loader_from_dataset(
        dataset,
        loader_cfg,
        config_path=f"cfg.data.{split}.loader",
        default_batch_size=batch_size,
        default_shuffle=not (overfit_enabled and split in overfit_splits),
        default_drop_last=True,
        default_num_workers=num_workers,
        default_pin_memory=torch.cuda.is_available(),
        sampler=sampler,
        persistent_workers_default=True,
        prefetch_factor_default=2,
    )
