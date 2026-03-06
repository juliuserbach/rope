"""Policy training dataloader construction helpers."""

from __future__ import annotations

from typing import Any

import torch
from hydra.utils import get_class, instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torchvision import transforms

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
    """
    Build a dataloader either by instantiating the structured Hydra config
    (preferred) or by falling back to the legacy root/transform path.
    """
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

    if isinstance(split_cfg, DictConfig) and "dataset" in split_cfg:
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

    # Legacy fallback
    mean = [0.5] * img_channels
    std = [0.5] * img_channels
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    dataset_cls = get_class(data_cfg.dataset)
    download_flag = bool(getattr(data_cfg, "download", True))
    shuffle_flag = True
    if "train" in data_cfg and "shuffle" in data_cfg.train:
        shuffle_flag = bool(data_cfg.train.shuffle)
    root_attr = "root" if hasattr(data_cfg, "root") else "data_root"
    root_value = getattr(data_cfg, root_attr, None)
    if root_value is None:
        raise ValueError(
            "Legacy data configs must expose either 'root' or 'data_root'."
        )
    root_path = to_absolute_path(str(root_value))
    dataset_kwargs: dict[str, Any] = {
        "train": True,
        "download": download_flag,
        "transform": transform,
    }
    try:
        dataset = dataset_cls(root=root_path, **dataset_kwargs)
    except TypeError:
        dataset = dataset_cls(data_root=root_path, **dataset_kwargs)

    sampler = maybe_make_distributed_sampler(
        dataset,
        distributed=distributed,
        split=split,
        world_size=world_size,
        rank=rank,
        shuffle=shuffle_flag,
        drop_last=True,
    )
    if sampler is not None:
        shuffle_flag = False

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
        shuffle_flag = False

    effective_batch_size = (
        int(loader_batch_size_override)
        if loader_batch_size_override is not None
        else int(batch_size)
    )
    return DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=shuffle_flag,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
