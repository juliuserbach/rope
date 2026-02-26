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
    pca_path: Path | None
    tsne_path: Path | None
    prior_path: Path | None
    num_images: int
    mode_psnr: float
    sample_psnr: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize VAE reconstructions for ImageNet and FFHQ. "
            "Saves recon grids with columns: original | recon(mode) | recon(sample), "
            "plus latent RGB maps where PCA/t-SNE reduce channel dimension to 3."
        )
    )
    parser.add_argument("--imagenet-ckpt", type=Path, default=None)
    parser.add_argument("--ffhq-ckpt", type=Path, default=None)
    parser.add_argument("--imagenet-config-name", type=str, default="imagenet_vae")
    parser.add_argument("--ffhq-config-name", type=str, default="ffhq_vae")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vae_viz"))
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--num-prior-samples", type=int, default=8)
    parser.add_argument(
        "--tsne-perplexity",
        type=float,
        default=30.0,
        help="Target t-SNE perplexity (auto-clamped based on num-images).",
    )
    parser.add_argument(
        "--tsne-steps",
        type=int,
        default=750,
        help="Number of optimization steps for t-SNE.",
    )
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


def _pca_nd(features: torch.Tensor, n_components: int) -> torch.Tensor:
    if features.shape[0] < 2:
        raise ValueError("Need at least 2 samples for PCA.")
    if n_components <= 0:
        raise ValueError("n_components must be > 0.")
    q = min(int(n_components), int(features.shape[0]), int(features.shape[1]))
    centered = features - features.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(centered, q=q, center=False)
    coords = centered @ v[:, :q]
    if q < n_components:
        pad = torch.zeros((coords.shape[0], n_components - q), dtype=coords.dtype)
        coords = torch.cat([coords, pad], dim=1)
    return coords


def _pairwise_sq_dist(x: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    dist = x2 + x2.t() - (2.0 * (x @ x.t()))
    return dist.clamp_min_(0.0)


def _tsne_joint_probabilities(dist_sq: torch.Tensor, perplexity: float, max_iter: int = 50) -> torch.Tensor:
    n = int(dist_sq.shape[0])
    log_perp = float(torch.log(torch.tensor(float(perplexity))).item())
    p_cond = torch.zeros((n, n), dtype=dist_sq.dtype)
    inf = float("inf")

    for i in range(n):
        mask = torch.ones(n, dtype=torch.bool)
        mask[i] = False
        d = dist_sq[i, mask]
        beta = 1.0
        beta_min = -inf
        beta_max = inf
        this_p = torch.zeros_like(d)

        for _ in range(max_iter):
            this_p = torch.exp(-d * beta)
            sum_p = this_p.sum()
            if float(sum_p.item()) <= 0.0:
                sum_p = torch.tensor(1.0e-12, dtype=d.dtype)
            entropy = torch.log(sum_p) + beta * (d * this_p).sum() / sum_p
            hdiff = float(entropy.item()) - log_perp
            if abs(hdiff) < 1.0e-5:
                break
            if hdiff > 0.0:
                beta_min = beta
                beta = beta * 2.0 if beta_max == inf else 0.5 * (beta + beta_max)
            else:
                beta_max = beta
                beta = beta * 0.5 if beta_min == -inf else 0.5 * (beta + beta_min)

        this_p = this_p / torch.clamp(this_p.sum(), min=1.0e-12)
        p_cond[i, mask] = this_p

    p = (p_cond + p_cond.t()) / (2.0 * n)
    return p.clamp_min_(1.0e-12)


def _tsne_nd(
    features: torch.Tensor,
    *,
    n_components: int,
    perplexity: float,
    steps: int,
    seed: int,
    early_exaggeration: float = 12.0,
) -> torch.Tensor:
    n = int(features.shape[0])
    if n < 3:
        raise ValueError("Need at least 3 samples for t-SNE.")
    if steps <= 0:
        raise ValueError("t-SNE steps must be > 0.")

    x = features - features.mean(dim=0, keepdim=True)
    x = x / torch.clamp(x.std(dim=0, keepdim=True), min=1.0e-6)

    dist_sq = _pairwise_sq_dist(x)
    effective_perp = float(min(max(2.0, perplexity), (n - 1) - 1.0e-3))
    p = _tsne_joint_probabilities(dist_sq, perplexity=effective_perp)

    generator = torch.Generator(device=x.device)
    generator.manual_seed(int(seed))
    if n_components <= 0:
        raise ValueError("n_components must be > 0.")
    y = 1.0e-4 * torch.randn((n, n_components), generator=generator, dtype=x.dtype)
    velocity = torch.zeros_like(y)
    gains = torch.ones_like(y)
    lr = 200.0
    exag_steps = min(250, steps // 2)

    for step in range(steps):
        y_sq = (y * y).sum(dim=1, keepdim=True)
        num = 1.0 / torch.clamp(1.0 + y_sq + y_sq.t() - (2.0 * (y @ y.t())), min=1.0e-12)
        num.fill_diagonal_(0.0)
        q = num / torch.clamp(num.sum(), min=1.0e-12)
        q = q.clamp_min(1.0e-12)

        p_use = p * early_exaggeration if step < exag_steps else p
        pq = (p_use - q) * num
        grad = 4.0 * ((torch.diag(pq.sum(dim=1)) - pq) @ y)

        momentum = 0.5 if step < 250 else 0.8
        sign_change = grad.sign() != velocity.sign()
        gains = torch.where(sign_change, gains + 0.2, gains * 0.8).clamp_min_(0.01)
        velocity = (momentum * velocity) - (lr * gains * grad)
        y = y + velocity
        y = y - y.mean(dim=0, keepdim=True)

    return y


def _coords_to_unit_rgb(coords: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected [N,3] coords, got {tuple(coords.shape)}")
    mins = coords.min(dim=0, keepdim=True).values
    maxs = coords.max(dim=0, keepdim=True).values
    denom = (maxs - mins).clamp_min(1.0e-8)
    unit = (coords - mins) / denom
    rgb = unit.reshape(h, w, 3).permute(2, 0, 1).contiguous()
    return rgb.clamp(0.0, 1.0)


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
    tsne_perplexity: float,
    tsne_steps: int,
    seed: int,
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

    pca_path: Path | None = None
    tsne_path: Path | None = None
    if latents_mode.ndim == 4:
        b, c, h, w = latents_mode.shape
        num_points = int(h * w)
        pca_tiles: list[torch.Tensor] = []
        tsne_tiles: list[torch.Tensor] = []
        for idx in range(int(b)):
            z = latents_mode[idx].detach().float().cpu()
            points = z.permute(1, 2, 0).reshape(h * w, c)

            if num_points >= 2:
                pca_coords = _pca_nd(points, n_components=3)
                pca_tiles.append(_coords_to_unit_rgb(pca_coords, int(h), int(w)))

            if num_points >= 3:
                tsne_coords = _tsne_nd(
                    points,
                    n_components=3,
                    perplexity=float(tsne_perplexity),
                    steps=int(tsne_steps),
                    seed=int(seed) + idx,
                )
                tsne_tiles.append(_coords_to_unit_rgb(tsne_coords, int(h), int(w)))

        if pca_tiles:
            pca_path = out_dir / "latent_pca_rgb.png"
            save_image(torch.stack(pca_tiles, dim=0), pca_path, nrow=min(4, int(b)))
        else:
            print(f"[Warn] Skipping PCA latent RGB maps for '{dataset_name}': need H*W >= 2.")
        if tsne_tiles:
            tsne_path = out_dir / "latent_tsne_rgb.png"
            save_image(torch.stack(tsne_tiles, dim=0), tsne_path, nrow=min(4, int(b)))
        else:
            print(f"[Warn] Skipping t-SNE latent RGB maps for '{dataset_name}': need H*W >= 3.")
    else:
        print(
            f"[Warn] Skipping PCA/t-SNE latent RGB maps for '{dataset_name}': "
            f"expected latent shape [B,C,H,W], got {tuple(latents_mode.shape)}."
        )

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
        pca_path=pca_path,
        tsne_path=tsne_path,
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
    if args.tsne_perplexity <= 0:
        raise ValueError("--tsne-perplexity must be > 0.")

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
            tsne_perplexity=float(args.tsne_perplexity),
            tsne_steps=int(args.tsne_steps),
            seed=int(args.seed),
        )
        results.append(result)

    print(f"Saved visualizations to: {out_root}")
    for res in results:
        print(
            f"[{res.dataset_name}] n={res.num_images}, "
            f"PSNR(mode)={res.mode_psnr:.2f} dB, PSNR(sample)={res.sample_psnr:.2f} dB"
        )
        print(f"  recon: {res.recon_path}")
        if res.pca_path is not None:
            print(f"  pca: {res.pca_path}")
        if res.tsne_path is not None:
            print(f"  tsne: {res.tsne_path}")
        if res.prior_path is not None:
            print(f"  prior: {res.prior_path}")


if __name__ == "__main__":
    main()
