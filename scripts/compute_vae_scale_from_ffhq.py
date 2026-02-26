#!/usr/bin/env python3
"""Compute latent std for a VAE checkpoint on FFHQ and persist scale metadata.

This script is intended for VAE checkpoints produced by this repository
(e.g. `checkpoint_step_*.pt` from `pretrain_generator.py`) where VAE weights
live under the `vae` key and model config under `config.vae`.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm


DEFAULT_DATA_CONFIG = Path("config/data/ffhq256_images_wds.yaml")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _is_state_dict(candidate: Any) -> bool:
    if not isinstance(candidate, dict) or not candidate:
        return False
    for value in candidate.values():
        return torch.is_tensor(value)
    return False


def _extract_vae_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if _is_state_dict(checkpoint):
        return checkpoint
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dict or a raw state_dict.")

    for key in ("vae", "model_state_dict", "model", "state_dict"):
        value = checkpoint.get(key)
        if _is_state_dict(value):
            return value

    raise KeyError(
        "Could not find VAE weights in checkpoint. Expected one of keys: "
        "'vae', 'model_state_dict', 'model', or 'state_dict'."
    )


def _extract_vae_cfg(checkpoint: dict[str, Any], fallback_cfg_path: str | None) -> dict[str, Any]:
    cfg = checkpoint.get("config")
    if isinstance(cfg, dict):
        vae_cfg = cfg.get("vae")
        if isinstance(vae_cfg, dict) and "_target_" in vae_cfg:
            return copy.deepcopy(vae_cfg)

    if fallback_cfg_path is None:
        raise KeyError(
            "Could not find checkpoint['config']['vae'] with a _target_. "
            "Pass --vae-config to provide a VAE config file."
        )

    loaded = OmegaConf.load(fallback_cfg_path)
    loaded_dict = OmegaConf.to_container(loaded, resolve=True)
    if not isinstance(loaded_dict, dict):
        raise TypeError(f"VAE config at {fallback_cfg_path} did not resolve to a dict.")
    if "_target_" not in loaded_dict:
        raise KeyError(f"VAE config at {fallback_cfg_path} is missing '_target_'.")
    return loaded_dict


def _sanitize_vae_cfg_for_instantiation(vae_cfg: dict[str, Any]) -> dict[str, Any]:
    sanitized = copy.deepcopy(vae_cfg)
    removed_keys: list[str] = []

    # Keep this explicit and minimal. Only drop known config-control fields
    # that are not constructor args for model classes.
    for key in ("enabled", "scaling_factor", "latent_std"):
        if key in sanitized:
            sanitized.pop(key, None)
            removed_keys.append(key)

    if removed_keys:
        print(f"Sanitized VAE config keys: {sorted(set(removed_keys))}")
    return sanitized


def _build_ffhq_loader(
    data_cfg_path: str,
    batch_size: int,
    num_workers: int,
    shard_pattern: str | None,
    image_resolution: int | None,
    epoch_length: int | None,
    shuffle_buffer: int | None,
    device: torch.device,
) -> DataLoader:
    base_data_cfg = OmegaConf.load(data_cfg_path)
    root_cfg = OmegaConf.create(
        {
            "data": base_data_cfg,
            "trainer": {
                "batch_size": int(batch_size),
                "num_workers": int(num_workers),
            },
        }
    )

    if shard_pattern is not None:
        root_cfg.data.shard_pattern = shard_pattern
    if image_resolution is not None:
        root_cfg.data.image_resolution = int(image_resolution)
    if epoch_length is not None:
        root_cfg.data.epoch_length = int(epoch_length)

    dataset_cfg = OmegaConf.select(root_cfg, "data.train.dataset")
    if dataset_cfg is None:
        raise KeyError(f"Missing data.train.dataset in {data_cfg_path}.")

    if shuffle_buffer is not None and "shuffle_buffer" in dataset_cfg:
        dataset_cfg.shuffle_buffer = int(shuffle_buffer)

    dataset = instantiate(dataset_cfg)

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
    )


def _compute_latent_stats(
    vae: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int | None,
    use_mode: bool,
) -> tuple[float, float, int, int]:
    sample_count = 0
    latent_value_count = 0
    sum_x = torch.zeros((), dtype=torch.float64, device=device)
    sum_x2 = torch.zeros((), dtype=torch.float64, device=device)

    vae.eval()
    with torch.no_grad():
        iterator = tqdm(loader, desc="Computing latent std", leave=True)
        for batch in iterator:
            if isinstance(batch, (tuple, list)):
                images = batch[0]
            else:
                images = batch
            if not torch.is_tensor(images):
                raise TypeError(f"Expected image tensor batch, got {type(images)!r}.")
            if images.ndim != 4:
                raise ValueError(f"Expected image batch of shape [B, C, H, W], got {tuple(images.shape)}.")

            if max_samples is not None:
                remaining = int(max_samples) - sample_count
                if remaining <= 0:
                    break
                if images.shape[0] > remaining:
                    images = images[:remaining]

            images = images.to(device, non_blocking=True)
            posterior = vae.encode(images)
            if use_mode:
                latents = posterior.mode()
            else:
                latents = posterior.sample()

            latents = latents.to(dtype=torch.float64)
            sum_x += latents.sum()
            sum_x2 += (latents * latents).sum()
            sample_count += int(images.shape[0])
            latent_value_count += int(latents.numel())

            if latent_value_count > 0:
                mean = (sum_x / latent_value_count).item()
                var = max((sum_x2 / latent_value_count).item() - mean * mean, 0.0)
                std = math.sqrt(var)
                iterator.set_postfix(latent_std=f"{std:.6f}")

    if latent_value_count <= 1:
        raise RuntimeError("Not enough latent samples to compute standard deviation.")

    mean = (sum_x / latent_value_count).item()
    variance = max((sum_x2 / latent_value_count).item() - mean * mean, 0.0)
    std = math.sqrt(variance)
    return mean, std, sample_count, latent_value_count


def _default_output_path(checkpoint_path: Path) -> Path:
    stem = checkpoint_path.stem
    suffix = checkpoint_path.suffix
    return checkpoint_path.with_name(f"{stem}_scaled{suffix}")


def _assert_close(actual: Any, expected: float, name: str, atol: float = 1.0e-8, rtol: float = 1.0e-6) -> None:
    if not isinstance(actual, (float, int)):
        raise TypeError(f"{name} must be numeric, got {type(actual)!r}.")
    if not math.isclose(float(actual), float(expected), rel_tol=rtol, abs_tol=atol):
        raise ValueError(
            f"{name} mismatch after save: expected {expected:.10f}, got {float(actual):.10f}."
        )


def _verify_written_checkpoint(
    output_path: Path,
    *,
    expected_latent_std: float,
    expected_scale_factor: float,
    require_config_vae_update: bool,
) -> None:
    written = torch.load(output_path, map_location="cpu")
    if not isinstance(written, dict):
        raise TypeError(
            "Written checkpoint is not a dict payload; cannot verify scale metadata."
        )

    for key in ("latent_std", "scale_factor", "scaling_factor"):
        if key not in written:
            raise KeyError(f"Written checkpoint is missing top-level key '{key}'.")

    _assert_close(written["latent_std"], expected_latent_std, "checkpoint['latent_std']")
    _assert_close(written["scale_factor"], expected_scale_factor, "checkpoint['scale_factor']")
    _assert_close(
        written["scaling_factor"], expected_scale_factor, "checkpoint['scaling_factor']"
    )

    config_obj = written.get("config")
    if require_config_vae_update:
        if not isinstance(config_obj, dict):
            raise KeyError("Written checkpoint is missing dict key 'config'.")
        vae_obj = config_obj.get("vae")
        if not isinstance(vae_obj, dict):
            raise KeyError("Written checkpoint is missing dict key 'config.vae'.")
        if "scale_factor" not in vae_obj:
            raise KeyError("Written checkpoint is missing key 'config.vae.scale_factor'.")
        _assert_close(
            vae_obj["scale_factor"],
            expected_scale_factor,
            "checkpoint['config']['vae']['scale_factor']",
        )

        if "scaling_factor" in vae_obj:
            _assert_close(
                vae_obj["scaling_factor"],
                expected_scale_factor,
                "checkpoint['config']['vae']['scaling_factor']",
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute latent std on FFHQ for a VAE checkpoint and write scale metadata "
            "(latent_std, scale_factor, scaling_factor)."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint to read.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output checkpoint path. Defaults to '<checkpoint>_scaled.pt' unless --in-place is used.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input checkpoint in place.",
    )
    parser.add_argument(
        "--data-config",
        type=str,
        default=str(DEFAULT_DATA_CONFIG),
        help="Path to FFHQ data config (default: config/data/ffhq256_images_wds.yaml).",
    )
    parser.add_argument(
        "--shard-pattern",
        type=str,
        default=None,
        help="Optional override for FFHQ image WebDataset shard pattern.",
    )
    parser.add_argument(
        "--image-resolution",
        type=int,
        default=None,
        help="Optional override for FFHQ image resolution.",
    )
    parser.add_argument(
        "--epoch-length",
        type=int,
        default=None,
        help="Optional override for dataset epoch length.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=1,
        help="Dataset shuffle buffer; set to 1 for deterministic ordering.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for FFHQ pass.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=70000,
        help="Maximum number of images to use for std estimation (default: 70000).",
    )
    parser.add_argument(
        "--use-mode",
        action="store_true",
        help="Use posterior mode instead of sampling when computing latents.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--vae-config",
        type=str,
        default=None,
        help="Fallback VAE config path if checkpoint has no config.vae target.",
    )
    parser.add_argument(
        "--load-strict",
        action="store_true",
        help="Load VAE state dict strictly (default: False).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if args.in_place:
        output_path = checkpoint_path
    elif args.output is not None:
        output_path = args.output.expanduser().resolve()
    else:
        output_path = _default_output_path(checkpoint_path)

    device = torch.device(args.device)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a dict checkpoint payload.")

    vae_cfg = _extract_vae_cfg(checkpoint, args.vae_config)
    vae_cfg = _sanitize_vae_cfg_for_instantiation(vae_cfg)
    vae_cfg["ckpt_path"] = None
    vae = instantiate(OmegaConf.create(vae_cfg))

    vae_state = _extract_vae_state_dict(checkpoint)
    missing, unexpected = vae.load_state_dict(vae_state, strict=bool(args.load_strict))
    if missing:
        print(f"Warning: missing keys when loading VAE ({len(missing)}).")
    if unexpected:
        print(f"Warning: unexpected keys when loading VAE ({len(unexpected)}).")

    vae = vae.to(device).eval()

    print("Building FFHQ image loader...")
    loader = _build_ffhq_loader(
        data_cfg_path=args.data_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shard_pattern=args.shard_pattern,
        image_resolution=args.image_resolution,
        epoch_length=args.epoch_length,
        shuffle_buffer=args.shuffle_buffer,
        device=device,
    )

    print(
        "Computing latent statistics "
        f"(max_samples={args.max_samples}, use_mode={args.use_mode}, device={device})..."
    )
    mean, latent_std, sample_count, latent_count = _compute_latent_stats(
        vae=vae,
        loader=loader,
        device=device,
        max_samples=args.max_samples,
        use_mode=args.use_mode,
    )

    if latent_std <= 0.0:
        raise RuntimeError(f"Computed non-positive latent std: {latent_std}")

    scale_factor = 1.0 / latent_std

    checkpoint["latent_std"] = float(latent_std)
    checkpoint["scale_factor"] = float(scale_factor)
    checkpoint["scaling_factor"] = float(scale_factor)

    config_obj = checkpoint.get("config")
    updated_config_vae = False
    if isinstance(config_obj, dict):
        vae_obj = config_obj.get("vae")
        if isinstance(vae_obj, dict):
            vae_obj["scale_factor"] = float(scale_factor)
            # Keep config.vae constructor-compatible: only touch scaling_factor if it
            # already exists in the serialized config.
            if "scaling_factor" in vae_obj:
                vae_obj["scaling_factor"] = float(scale_factor)
            updated_config_vae = True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    _verify_written_checkpoint(
        output_path,
        expected_latent_std=float(latent_std),
        expected_scale_factor=float(scale_factor),
        require_config_vae_update=updated_config_vae,
    )
    print("Verified: scale metadata persisted in checkpoint payload.")

    print("Done.")
    print(f"Latent mean:     {mean:.8f}")
    print(f"Latent std:      {latent_std:.8f}")
    print(f"Scale factor:    {scale_factor:.8f}")
    print(f"Num images:      {sample_count}")
    print(f"Num latent vals: {latent_count}")
    print(f"Wrote checkpoint: {output_path}")


if __name__ == "__main__":
    main()
