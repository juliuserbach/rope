"""
Utilities to compute FID / IS for a model that uses a planner + arbitrary-order generator.

This module provides a simple helper `evaluate_fid_combined` that uses
`src.combined_generator.CombinedGenerator` to sample images and then calls
`torch_fidelity.calculate_metrics` to compute FID/IS. If `torch_fidelity` is not
installed the helper raises an informative error with an install hint.

The implementation writes generated images to a temporary directory and points
torch_fidelity at that directory for metrics computation. Images are clamped to
[0,1] and saved as PNGs.
"""

import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Optional
import argparse
from contextlib import contextmanager
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data import ffhq_dataloader

try:
    import torch_fidelity
except Exception:  # pragma: no cover - informative fallback
    torch_fidelity = None

from src.combined_generator import CombinedGenerator
from src.utils import decode
# hydra imports are only required for the hydra-config helper; import lazily
from torchvision import transforms, datasets, models

if torch_fidelity is not None:
    from torch_fidelity.defaults import DEFAULTS as _FID_DEFAULTS
    from torch_fidelity.datasets import ImagesPathDataset
    from torch_fidelity.metric_fid import KEY_METRIC_FID, fid_statistics_to_metric
    from torch_fidelity.metric_isc import isc_features_to_metric
    from torch_fidelity.utils import create_feature_extractor


def _save_image_tensor(img: torch.Tensor, path: Path) -> None:
    """Save a tensor image (C,H,W) in [0,1] to path as PNG."""
    img = img.clamp(0.0, 1.0)
    # convert to HWC uint8
    arr = (img.mul(255).to(dtype=torch.uint8).cpu().permute(1, 2, 0).numpy())
    Image.fromarray(arr).save(path)


def evaluate_fid_combined(
    planner: object,
    generator: object,
    device: torch.device,
    *,
    vae: object | None = None,
    num_images: int = 1000,
    batch_size: int = 16,
    num_classes: Optional[int] = None,
    tmp_dir: Optional[Path] = None,
    sample_mode: str = "sample",
    fid_statistics_file: Optional[Path] = None,
    real_dataset_path: Optional[Path] = None,
) -> dict:
    """Generate `num_images` using planner+generator and compute FID/IS.

    Args:
        planner: PointerPlanner-like module.
        generator: ArbitraryOrderGenerator-like module.
        device: torch.device to run generation on.
        num_images: total number of images to generate.
        batch_size: per-batch generation size.
        num_classes: optional integer. If provided, images will be generated
            conditioned on class labels 0..num_classes-1, distributed as
            evenly as possible across `num_images` (cycled to fill).
        tmp_dir: optional directory to save generated images. If None, a temp
            dir is created and removed after metrics are computed.
        sample_mode: either 'sample' or 'greedy'.
        fid_statistics_file: optional .npz statistics file for FID reference. When running
            with ``torch.distributed`` initialized this must be provided to leverage
            all GPUs for the FID computation; otherwise the fallback computes metrics
            on rank 0 only.
        real_dataset_path: optional directory of real images used as the FID reference.
            When provided and `fid_statistics_file` is None, torch_fidelity will traverse
            the directory, compute statistics once, and reuse them from its cache on
            subsequent runs.

    Returns:
        metrics dict returned by `torch_fidelity.calculate_metrics`.
    """
    if torch_fidelity is None:
        raise RuntimeError(
            "torch_fidelity is required for FID calculation. Install with: ``pip install torch-fidelity``"
        )

    if fid_statistics_file is None and real_dataset_path is None:
        raise ValueError(
            "FID evaluation requires either `fid_statistics_file` or `real_dataset_path` to be provided."
        )

    latent_mode = vae is not None
    if latent_mode and vae is None:
        raise ValueError(
            "Generator is configured for latent_mode but no VAE was provided for decoding."
        )

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return _evaluate_fid_distributed(
            planner=planner,
            generator=generator,
            vae=vae,
            latent_mode=latent_mode,
            device=device,
            num_images=num_images,
            batch_size=batch_size,
            num_classes=num_classes,
            tmp_dir=tmp_dir,
            sample_mode=sample_mode,
            real_dataset_path=real_dataset_path,
        )
    return _evaluate_fid_single(
        planner=planner,
        generator=generator,
        vae=vae,
        latent_mode=latent_mode,
        device=device,
        num_images=num_images,
        batch_size=batch_size,
        num_classes=num_classes,
        tmp_dir=tmp_dir,
        sample_mode=sample_mode,
        real_dataset_path=real_dataset_path,
    )


def _evaluate_fid_single(
    planner: object,
    generator: object,
    *,
    vae: object | None,
    latent_mode: bool,
    device: torch.device | str,
    num_images: int,
    batch_size: int,
    num_classes: Optional[int],
    tmp_dir: Optional[Path],
    sample_mode: str,
    fid_statistics_file: Optional[Path],
    real_dataset_path: Optional[Path],
) -> dict:
    device = torch.device(device)
    planner = planner.to(device)
    generator = generator.to(device)
    planner.eval()
    generator.eval()

    combo = CombinedGenerator(planner=planner, generator=generator)

    tmp_path, owns_tmp = _prepare_tmp_dir_single(tmp_dir)
    labels_seq = _prepare_label_cycle(num_classes)
    width = _filename_width(num_images)

    generated = 0
    t0 = time.time()

    with _vae_on_device(vae, device) as active_vae:
        while generated < num_images:
            cur_indices = list(range(generated, min(generated + batch_size, num_images)))
            cond = _build_condition_tensor(labels_seq, cur_indices, device)

            with torch.no_grad():
                images, _, _ = combo.sample(
                    batch_size=len(cur_indices),
                    condition=cond,
                    greedy=(sample_mode == "greedy"),
                )

            if latent_mode:
                decoded = decode(active_vae, images, output_range="unit")
            else:
                decoded = images.clamp(0.0, 1.0)

            decoded = decoded.detach().cpu()
            for b, global_idx in enumerate(cur_indices):
                path = tmp_path / f"{global_idx:0{width}d}.png"
                _save_image_tensor(decoded[b], path)

            generated += len(cur_indices)

    elapsed = time.time() - t0
    print(f"Generated {num_images} images in {elapsed:.2f}s -> saved to {tmp_path}")

    metrics = torch_fidelity.calculate_metrics(
        input1=str(tmp_path),
        input2=str(real_dataset_path) if real_dataset_path is not None else None,
        fid_statistics_file=str(fid_statistics_file) if fid_statistics_file is not None else None,
        cuda=torch.cuda.is_available(),
        isc=True,
        fid=True,
        kid=False,
        prc=False,
        verbose=False,
        samples_find_deep=True,
    )

    if owns_tmp:
        try:
            shutil.rmtree(tmp_path)
        except Exception:
            pass

    return metrics


def _evaluate_fid_distributed(
    planner: object,
    generator: object,
    *,
    vae: object | None,
    latent_mode: bool,
    device: torch.device | str,
    num_images: int,
    batch_size: int,
    num_classes: Optional[int],
    tmp_dir: Optional[Path],
    sample_mode: str,
    real_dataset_path: Optional[Path],
) -> dict:
    device = torch.device(device)
    planner = planner.to(device)
    generator = generator.to(device)
    planner.eval()
    generator.eval()

    combo = CombinedGenerator(planner=planner, generator=generator)

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    tmp_path, owns_tmp = _prepare_tmp_dir_distributed(tmp_dir, rank)
    labels_seq = _prepare_label_cycle(num_classes)
    width = _filename_width(num_images)

    local_count, offset = _split_across_ranks(num_images, world_size, rank)
    local_indices = list(range(offset, offset + local_count))

    t0 = time.time()
    produced = 0

    with _vae_on_device(vae, device) as active_vae:
        while produced < local_count:
            cur_indices = local_indices[
                produced : produced + min(batch_size, local_count - produced)
            ]
            if not cur_indices:
                break
            cond = _build_condition_tensor(labels_seq, cur_indices, device)
            with torch.no_grad():
                images, _, _ = combo.sample(
                    batch_size=len(cur_indices),
                    condition=cond,
                    greedy=(sample_mode == "greedy"),
                )
            if latent_mode:
                decoded = decode(active_vae, images, output_range="unit")
            else:
                decoded = images.clamp(0.0, 1.0)
            decoded = decoded.detach().cpu()
            for b, global_idx in enumerate(cur_indices):
                path = tmp_path / f"{global_idx:0{width}d}.png"
                _save_image_tensor(decoded[b], path)
            produced += len(cur_indices)

    dist.barrier()
    if rank == 0:
        elapsed = time.time() - t0
        print(f"[FID] Generated {num_images} images across {world_size} ranks in {elapsed:.2f}s -> saved to {tmp_path}")

    # compute FID/IS on rank 0 only; others wait
    if rank == 0:
        metrics = torch_fidelity.calculate_metrics(
            input1=str(tmp_path),
            input2=str(real_dataset_path) if real_dataset_path is not None else None,
            cuda=torch.cuda.is_available(),
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
            samples_find_deep=True,
        )
    else:
        metrics = None  

    dist.barrier()
    metrics = _broadcast_metrics(metrics, src=0)

    dist.barrier()
    if owns_tmp and rank == 0:
        try:
            shutil.rmtree(tmp_path)
        except Exception:
            pass

    return metrics



def _broadcast_metrics(metrics: Optional[dict], src: int = 0) -> dict:
    current_rank = dist.get_rank()
    payload = [metrics if current_rank == src else None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0] or {}


def _prepare_tmp_dir_single(tmp_dir: Optional[Path]) -> tuple[Path, bool]:
    if tmp_dir is None:
        path = Path(tempfile.mkdtemp(prefix="fid_gen_"))
        return path, True
    path = Path(tmp_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path, False


def _prepare_tmp_dir_distributed(tmp_dir: Optional[Path], rank: int) -> tuple[Path, bool]:
    if tmp_dir is None:
        if rank == 0:
            path = Path(tempfile.mkdtemp(prefix="fid_gen_"))
        else:
            path = None
        payload = [str(path) if path is not None else None]
        dist.broadcast_object_list(payload, src=0)
        shared = Path(payload[0])
        if rank != 0:
            shared.mkdir(parents=True, exist_ok=True)
        owns_tmp = rank == 0
        return shared, owns_tmp

    path = Path(tmp_dir)
    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    return path, False


def _prepare_label_cycle(num_classes: Optional[int]) -> Optional[List[int]]:
    if num_classes is None:
        return None
    try:
        n_cls = int(num_classes)
    except Exception as exc:  # pragma: no cover
        raise ValueError("num_classes must be an integer if provided") from exc
    if n_cls <= 0:
        return None
    return list(range(n_cls))


def _build_condition_tensor(
    labels_seq: Optional[List[int]],
    indices: List[int],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if labels_seq is None or not labels_seq:
        return None
    labels = [labels_seq[idx % len(labels_seq)] for idx in indices]
    return torch.tensor(labels, device=device, dtype=torch.long)


def _split_across_ranks(total: int, world_size: int, rank: int) -> tuple[int, int]:
    base = total // world_size
    remainder = total % world_size
    count = base + (1 if rank < remainder else 0)
    offset = base * rank + min(rank, remainder)
    return count, offset


def _filename_width(num_images: int) -> int:
    if num_images <= 0:
        return 5
    return max(5, len(str(num_images - 1)))


@contextmanager
def _vae_on_device(vae: object | None, device: torch.device | str):
    """Temporarily ensure the VAE is on the requested device for decoding."""
    if vae is None:
        yield None
        return

    target = torch.device(device)
    try:
        first_param = next(vae.parameters())
    except StopIteration:
        yield vae
        return

    orig_device = first_param.device
    orig_training = vae.training

    if orig_device != target:
        vae.to(target)
    vae.eval()

    try:
        yield vae
    finally:
        if orig_training:
            vae.train()
        if orig_device != target:
            vae.to(orig_device)


def compute_and_save_fid_stats_with_torch_fidelity(
    dataset_folder: Optional[str],
    out_path: str,
    cuda: bool = True,
    isc: bool = False,
    verbose: bool = False,
) -> tuple[dict, str]:
    """Use torch_fidelity to compute and save FID statistics for images in `image_folder`.

    This calls torch_fidelity.calculate_metrics with `input1=image_folder`,
    `input2=None` and `fid_statistics_file=out_path`. It requires torch_fidelity to
    be installed.
    """

    out_path = str(out_path)
    metrics = torch_fidelity.calculate_metrics(
        input1=dataset_folder,
        input2=dataset_folder,
        fid_statistics_file=None,
        cuda=cuda and torch.cuda.is_available(),
        isc=isc,
        fid=True,
        kid=False,
        prc=False,
        verbose=verbose,
        samples_find_deep=True,
        cache_root=out_path,
    )

    # torch_fidelity will write the .npz file at out_path; return metrics and path
    return metrics, out_path


if __name__ == "__main__":
    # compute fid stats for dataset config or folder
    parser = argparse.ArgumentParser(description="Compute and save FID statistics from a dataset config or folder.")
    parser.add_argument("--data-root", type=str, help="Path to image folder to override cfg data root or to use directly when no config is provided.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to use if using config (default: train).")
    parser.add_argument("--out-path", type=str, default="fid_stats/ffhq_256_stats.npz", help="Output .npz path to save FID stats.")
    args = parser.parse_args()
    # compute fid stats
    # for FFHQ 256, 

    compute_and_save_fid_stats_with_torch_fidelity(dataset_folder=args.data_root, out_path=args.out_path)
