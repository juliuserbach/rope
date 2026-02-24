#!/usr/bin/env python3
"""Visualize VAE reconstructions on ImageNet and FFHQ batches."""

from __future__ import annotations

import argparse
import copy
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torchvision.utils import save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.dataloader import build_loader_from_dataset


@dataclass
class VizResult:
    dataset_name: str
    out_dir: Path
    recon_path: Path
    prior_path: Path | None
    num_images: int
    mode_psnr: float
    sample_psnr: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize VAE reconstructions for ImageNet and FFHQ. "
            "Saves grids with columns: original | recon(mode) | recon(sample)."
        )
    )
    parser.add_argument("--imagenet-ckpt", type=Path, default=None)
    parser.add_argument("--ffhq-ckpt", type=Path, default=None)
    parser.add_argument("--imagenet-config-name", type=str, default="imagenet_vae")
    parser.add_argument("--ffhq-config-name", type=str, default="ffhq_vae")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vae_viz"))
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--num-prior-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "train"),
        help="Data split used for reconstructions.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str | None) -> torch.device:
    if device_arg:
        if device_arg.startswith("cuda") and not torch.cuda.is_available():
            print("[Warn] CUDA requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _compose_cfg(config_name: str) -> DictConfig:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    config_dir = str((PROJECT_ROOT / "config").resolve())
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name=config_name)
    return cfg


def _extract_images_from_batch(batch: Any) -> torch.Tensor:
    if isinstance(batch, (tuple, list)):
        if not batch:
            raise ValueError("Empty batch encountered.")
        images = batch[0]
    elif isinstance(batch, dict):
        images = None
        for key in ("images", "image", "pixel_values", "x"):
            value = batch.get(key)
            if value is not None:
                images = value
                break
    else:
        raise TypeError(f"Unsupported batch type: {type(batch)}")
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Expected image tensor, got {type(images)}")
    if images.ndim != 4:
        raise ValueError(f"Expected image batch [B,C,H,W], got {tuple(images.shape)}")
    return images


def _build_loader(cfg: DictConfig, split: str, batch_size: int, num_workers: int) -> DataLoader:
    split_cfg = OmegaConf.select(cfg, f"data.{split}", default=None)
    if split_cfg is None:
        fallback = "train" if split == "val" else "val"
        split_cfg = OmegaConf.select(cfg, f"data.{fallback}", default=None)
        if split_cfg is None:
            raise KeyError(f"No cfg.data.{split} or cfg.data.{fallback} found in config.")
        split = fallback

    dataset_cfg = OmegaConf.select(cfg, f"data.{split}.dataset")
    if dataset_cfg is None:
        raise KeyError(f"Missing cfg.data.{split}.dataset in config.")
    dataset = instantiate(dataset_cfg)

    loader_cfg_raw = OmegaConf.select(cfg, f"data.{split}.loader", default={})
    if loader_cfg_raw is None:
        loader_cfg = OmegaConf.create({})
    elif isinstance(loader_cfg_raw, DictConfig):
        loader_cfg = copy.deepcopy(loader_cfg_raw)
    else:
        loader_cfg = OmegaConf.create(loader_cfg_raw)
    loader_cfg.batch_size = int(batch_size)
    loader_cfg.num_workers = int(num_workers)

    return build_loader_from_dataset(
        dataset,
        loader_cfg,
        config_path=f"cfg.data.{split}.loader",
        default_batch_size=int(batch_size),
        default_shuffle=False,
        default_drop_last=False,
        default_num_workers=int(num_workers),
        default_pin_memory=torch.cuda.is_available(),
    )


def _build_vae(cfg: DictConfig, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    vae_cfg = OmegaConf.select(cfg, "vae", default=None)
    if vae_cfg is None:
        raise KeyError("Missing cfg.vae.")
    vae_cfg_dict = OmegaConf.to_container(vae_cfg, resolve=True)
    if not isinstance(vae_cfg_dict, dict):
        raise TypeError("cfg.vae must resolve to a mapping.")
    vae_cfg_dict = dict(vae_cfg_dict)
    vae_cfg_dict.pop("enabled", None)
    vae_cfg_dict["ckpt_path"] = str(checkpoint_path)

    vae = instantiate(OmegaConf.create(vae_cfg_dict))
    if not isinstance(vae, torch.nn.Module):
        raise TypeError("Instantiated VAE is not a torch.nn.Module.")
    vae.to(device)
    vae.eval()
    return vae


def _to_unit_range(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().clamp(-1.0, 1.0).add(1.0).mul_(0.5).clamp_(0.0, 1.0)


def _three_channel(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 1:
        return x.expand(3, -1, -1)
    if x.shape[0] > 3:
        return x[:3]
    return x


def _compute_psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    recon_u = _to_unit_range(recon)
    target_u = _to_unit_range(target)
    mse = F.mse_loss(recon_u, target_u, reduction="none").flatten(1).mean(dim=1)
    psnr = -10.0 * torch.log10(torch.clamp(mse, min=1.0e-10))
    return float(psnr.mean().item())


@torch.no_grad()
def visualize_dataset(
    *,
    cfg: DictConfig,
    dataset_name: str,
    checkpoint_path: Path,
    split: str,
    out_root: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    num_images: int,
    num_prior_samples: int,
) -> VizResult:
    loader = _build_loader(cfg, split=split, batch_size=batch_size, num_workers=num_workers)
    vae = _build_vae(cfg, checkpoint_path=checkpoint_path, device=device)
    param_dtype = next(vae.parameters()).dtype

    batch = next(iter(loader))
    images = _extract_images_from_batch(batch).to(device=device, dtype=param_dtype)
    images = images[:num_images]
    if images.shape[0] == 0:
        raise RuntimeError(f"No images available for dataset '{dataset_name}'.")

    posterior = vae.encode(images)
    latents_mode = posterior.mode()
    latents_sample = posterior.sample()
    recon_mode = vae.decode(latents_mode)
    recon_sample = vae.decode(latents_sample)

    out_dir = out_root / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    recon_tiles: list[torch.Tensor] = []
    for idx in range(images.shape[0]):
        recon_tiles.append(_three_channel(_to_unit_range(images[idx])))
        recon_tiles.append(_three_channel(_to_unit_range(recon_mode[idx])))
        recon_tiles.append(_three_channel(_to_unit_range(recon_sample[idx])))
    recon_grid = torch.stack(recon_tiles, dim=0)
    recon_path = out_dir / "recon_grid.png"
    save_image(recon_grid, recon_path, nrow=3)

    prior_path: Path | None = None
    if num_prior_samples > 0:
        z_shape = tuple(latents_mode.shape[1:])
        prior_z = torch.randn(
            int(num_prior_samples),
            *z_shape,
            device=device,
            dtype=latents_mode.dtype,
        )
        prior_decoded = vae.decode(prior_z)
        prior_vis = torch.stack(
            [_three_channel(_to_unit_range(img)) for img in prior_decoded], dim=0
        )
        prior_path = out_dir / "prior_samples.png"
        save_image(prior_vis, prior_path, nrow=min(4, int(num_prior_samples)))

    return VizResult(
        dataset_name=dataset_name,
        out_dir=out_dir,
        recon_path=recon_path,
        prior_path=prior_path,
        num_images=int(images.shape[0]),
        mode_psnr=_compute_psnr(recon_mode, images),
        sample_psnr=_compute_psnr(recon_sample, images),
    )


def main() -> None:
    args = parse_args()
    if args.imagenet_ckpt is None and args.ffhq_ckpt is None:
        raise ValueError("Provide at least one checkpoint: --imagenet-ckpt and/or --ffhq-ckpt.")
    if args.num_images <= 0:
        raise ValueError("--num-images must be > 0.")
    if args.batch_size < args.num_images:
        raise ValueError("--batch-size must be >= --num-images.")

    _seed_everything(int(args.seed))
    device = _resolve_device(args.device)

    out_root = args.output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, Path]] = []
    if args.imagenet_ckpt is not None:
        jobs.append(("imagenet", args.imagenet_config_name, args.imagenet_ckpt.expanduser().resolve()))
    if args.ffhq_ckpt is not None:
        jobs.append(("ffhq", args.ffhq_config_name, args.ffhq_ckpt.expanduser().resolve()))

    results: list[VizResult] = []
    for dataset_name, config_name, ckpt_path in jobs:
        cfg = _compose_cfg(config_name)
        result = visualize_dataset(
            cfg=cfg,
            dataset_name=dataset_name,
            checkpoint_path=ckpt_path,
            split=str(args.split),
            out_root=out_root,
            device=device,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            num_images=int(args.num_images),
            num_prior_samples=int(args.num_prior_samples),
        )
        results.append(result)

    print(f"Saved visualizations to: {out_root}")
    for res in results:
        print(
            f"[{res.dataset_name}] n={res.num_images}, "
            f"PSNR(mode)={res.mode_psnr:.2f} dB, PSNR(sample)={res.sample_psnr:.2f} dB"
        )
        print(f"  recon: {res.recon_path}")
        if res.prior_path is not None:
            print(f"  prior: {res.prior_path}")


if __name__ == "__main__":
    main()
