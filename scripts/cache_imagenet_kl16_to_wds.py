#!/usr/bin/env python3
"""
Cache ImageNet WebDataset image shards into KL16 latent WebDataset shards.

This script reads image TAR shards (for example, ImageNet class TARs), runs KL16
VAE encoding, and writes latent moments into sharded `.tar` files with keys:
  - `moments.npy`
  - `moments_flip.npy`
  - `cls.npy` (optional class index when available)
  - `meta.json` (source shard/key metadata)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vae import AutoencoderKL
from util.crop import center_crop_arr

try:
    import webdataset as wds
except ImportError:
    wds = None


IMAGE_EXTS = ("png", "jpg", "jpeg", "webp", "bmp")
SYNSET_RE = re.compile(r"^n\d{8}$")


def _build_mar_cache_transform(img_size: int):
    # Match external/mar/main_cache.py preprocessing exactly.
    return transforms.Compose(
        [
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


def _looks_like_remote_url(spec: str) -> bool:
    if "://" in spec:
        return True
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", spec))


def resolve_shard_urls(shard_pattern: str) -> list[str]:
    if wds is None:
        raise ImportError("webdataset is required. Install with: pip install webdataset")
    parts = [part.strip() for part in str(shard_pattern).split("::") if part.strip()]
    if not parts:
        raise ValueError("shard_pattern must not be empty.")

    base_dir = os.environ.get("HYDRA_ORIG_CWD") or os.getcwd()
    resolved_specs: list[str] = []
    for part in parts:
        if _looks_like_remote_url(part) or os.path.isabs(part):
            resolved_specs.append(part)
        else:
            resolved_specs.append(str((Path(base_dir) / part).resolve()))

    expand_urls = getattr(getattr(wds, "shardlists", None), "expand_urls", None)
    expanded = expand_urls("::".join(resolved_specs)) if callable(expand_urls) else resolved_specs
    urls: list[str] = []
    for spec in expanded:
        if _looks_like_remote_url(spec):
            urls.append(spec)
            continue
        if any(ch in spec for ch in "*?[]"):
            urls.extend(sorted(glob.glob(spec)))
        elif Path(spec).is_file():
            urls.append(spec)

    if not urls:
        raise FileNotFoundError(f"No shards matched '{shard_pattern}'.")
    return urls


def _extract_image_payload(sample: dict[str, Any]) -> Any:
    for ext in IMAGE_EXTS:
        if ext in sample:
            return sample[ext]
    for key, value in sample.items():
        lowered = str(key).lower()
        if lowered in IMAGE_EXTS:
            return value
        if any(lowered.endswith(f".{ext}") for ext in IMAGE_EXTS):
            return value
    raise KeyError(f"No image payload found in sample keys: {sorted(sample.keys())}")


def _to_pil_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
            array = tensor.permute(1, 2, 0).numpy()
        else:
            array = tensor.numpy()
        if array.dtype != np.uint8:
            max_value = float(array.max()) if array.size else 0.0
            if max_value <= 1.0:
                array = np.clip(array * 255.0, 0.0, 255.0)
            array = array.astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            max_value = float(array.max()) if array.size else 0.0
            if max_value <= 1.0:
                array = np.clip(array * 255.0, 0.0, 255.0)
            array = array.astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _infer_synset(source_key: str, source_url: str) -> str | None:
    key_name = Path(str(source_key)).name
    key_stem = Path(key_name).stem
    maybe = key_stem.split("_", 1)[0]
    if SYNSET_RE.fullmatch(maybe):
        return maybe
    url_stem = Path(str(source_url)).stem
    if SYNSET_RE.fullmatch(url_stem):
        return url_stem
    return None


def _build_synset_to_idx(shard_urls: list[str], override_json: str | None) -> dict[str, int]:
    if override_json:
        with Path(override_json).open("r", encoding="utf-8") as f:
            parsed = json.load(f)
        if not isinstance(parsed, dict):
            raise TypeError("--synset-map-json must define a dict: {synset: class_idx}.")
        return {str(k): int(v) for k, v in parsed.items()}

    synsets = set()
    for url in shard_urls:
        stem = Path(url).stem
        if SYNSET_RE.fullmatch(stem):
            synsets.add(stem)
    return {syn: idx for idx, syn in enumerate(sorted(synsets))}


def _process_sample(
    sample: dict[str, Any],
    *,
    image_transform,
    synset_to_idx: dict[str, int],
) -> dict[str, Any]:
    source_key = str(sample.get("__key__", ""))
    source_url = str(sample.get("__url__", ""))
    image = _to_pil_rgb(_extract_image_payload(sample))
    image_tensor = image_transform(image)

    synset = _infer_synset(source_key, source_url)
    class_idx = synset_to_idx.get(synset, -1) if synset is not None else -1
    return {
        "image": image_tensor,
        "source_key": source_key,
        "source_url": source_url,
        "synset": synset or "",
        "class_idx": int(class_idx),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cache ImageNet KL16 latents into WebDataset shards.")
    parser.add_argument(
        "--input-shards",
        type=str,
        default="data/ImageNet/train_class_tars/*.tar",
        help="Input WebDataset shard pattern for raw images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ImageNet/train_kl16_wds"),
        help="Output directory for latent shards.",
    )
    parser.add_argument("--img-size", type=int, default=256, help="Image resolution for VAE encoding.")
    parser.add_argument("--vae-ckpt", type=str, default="pretrained_models/vae/kl16.ckpt", help="KL16 checkpoint path.")
    parser.add_argument("--vae-embed-dim", type=int, default=16, help="KL16 embedding dimension.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size per process.")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--samples-per-shard", type=int, default=1000, help="Samples per output shard.")
    parser.add_argument(
        "--latent-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="Storage dtype for moments tensors.",
    )
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=None,
        help="Optional expected sample count for progress display.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for quick tests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing output tar shards before writing.",
    )
    parser.add_argument(
        "--synset-map-json",
        type=str,
        default=None,
        help="Optional JSON file containing {synset: class_idx}.",
    )
    return parser


def _init_dist() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return world_size, rank, local_rank


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if wds is None:
        raise ImportError("webdataset is required. Install with: pip install webdataset")

    world_size, rank, _local_rank = _init_dist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shard_urls = resolve_shard_urls(args.input_shards)
    synset_to_idx = _build_synset_to_idx(shard_urls, args.synset_map_json)
    if rank == 0:
        print(f"Resolved {len(shard_urls)} input shards.", flush=True)
        if synset_to_idx:
            print(f"Discovered {len(synset_to_idx)} synset->class mappings.", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_shards = sorted(output_dir.glob("*.tar"))
    if existing_shards:
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory '{output_dir}' already contains {len(existing_shards)} .tar files. "
                "Use --overwrite to remove them."
            )
        if world_size > 1:
            if rank == 0:
                for shard_path in existing_shards:
                    shard_path.unlink()
            torch.distributed.barrier()
        else:
            for shard_path in existing_shards:
                shard_path.unlink()

    dataset_kwargs: dict[str, Any] = {"shardshuffle": False}
    shardlists = getattr(wds, "shardlists", None)
    split_by_node = getattr(shardlists, "split_by_node", None)
    split_by_worker = getattr(shardlists, "split_by_worker", None)
    if callable(split_by_node):
        dataset_kwargs["nodesplitter"] = split_by_node
    if callable(split_by_worker):
        dataset_kwargs["workersplitter"] = split_by_worker

    sample_mapper = partial(
        _process_sample,
        image_transform=_build_mar_cache_transform(int(args.img_size)),
        synset_to_idx=synset_to_idx,
    )
    dataset = wds.WebDataset(shard_urls, **dataset_kwargs).decode("pil").map(sample_mapper)
    data_loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    vae = AutoencoderKL(
        embed_dim=int(args.vae_embed_dim),
        ch_mult=(1, 1, 2, 2, 4),
        ckpt_path=args.vae_ckpt,
    ).to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad_(False)

    tensor_dtype = torch.float16 if args.latent_dtype == "float16" else torch.float32
    if world_size > 1:
        shard_pattern = str(output_dir / f"rank{rank:05d}-%06d.tar")
    else:
        shard_pattern = str(output_dir / "shard-%06d.tar")

    progress = tqdm(
        total=args.expected_samples,
        desc=f"rank{rank}",
        disable=False,
        dynamic_ncols=True,
    )

    num_written = 0
    max_samples = int(args.max_samples) if args.max_samples is not None else None
    with wds.ShardWriter(shard_pattern, maxcount=int(args.samples_per_shard)) as sink:
        for batch in data_loader:
            images = batch["image"].to(device, non_blocking=True)
            with torch.no_grad():
                moments = vae.encode(images).parameters
                moments_flip = vae.encode(images.flip(dims=[3])).parameters

            moments = moments.detach().to(dtype=tensor_dtype, device="cpu").numpy()
            moments_flip = moments_flip.detach().to(dtype=tensor_dtype, device="cpu").numpy()
            class_idx = batch["class_idx"]
            source_keys = batch["source_key"]
            source_urls = batch["source_url"]
            synsets = batch["synset"]

            batch_size = moments.shape[0]
            for i in range(batch_size):
                if max_samples is not None and num_written >= max_samples:
                    break
                key = f"r{rank:03d}_{num_written:09d}"
                sample = {
                    "__key__": key,
                    "moments.npy": moments[i],
                    "moments_flip.npy": moments_flip[i],
                    "meta.json": {
                        "source_key": str(source_keys[i]),
                        "source_url": str(source_urls[i]),
                        "synset": str(synsets[i]),
                    },
                }
                cls_value = int(class_idx[i]) if torch.is_tensor(class_idx) else int(class_idx[i])
                if cls_value >= 0:
                    sample["cls.npy"] = np.asarray(cls_value, dtype=np.int64)
                sink.write(sample)
                num_written += 1
                progress.update(1)
            if max_samples is not None and num_written >= max_samples:
                break

    progress.close()
    print(
        f"[rank {rank}] Done. Wrote {num_written} samples to '{output_dir}'.",
        flush=True,
    )

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
