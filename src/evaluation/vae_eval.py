"""VAE reconstruction evaluation helpers."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src import fid_eval
from src.training import unwrap_model

def _extract_images_from_batch(batch: Any) -> torch.Tensor:
    if isinstance(batch, (tuple, list)):
        if not batch:
            raise ValueError("Empty batch received during VAE evaluation.")
        images = batch[0]
    elif isinstance(batch, dict):
        images = None
        for key in ("images", "image", "pixel_values", "x"):
            value = batch.get(key)
            if value is not None:
                images = value
                break
    else:
        raise TypeError(
            "Unsupported batch type for VAE evaluation. "
            f"Expected tuple/list/dict, got {type(batch)}."
        )
    if images is None:
        raise ValueError("Could not find image tensor in evaluation batch.")
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Expected image tensor, got {type(images)}.")
    return images


def _save_image_tensor_unit(img: torch.Tensor, path: Path) -> None:
    clamped = img.clamp(0.0, 1.0)
    array = (
        clamped.mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )
    Image.fromarray(array).save(path)


def _reset_eval_image_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for file_path in path.glob(pattern):
            try:
                file_path.unlink()
            except OSError:
                pass


@torch.no_grad()
def evaluate_vae_reconstruction(
    vae: torch.nn.Module | None,
    loader: DataLoader | None,
    device: torch.device,
    *,
    num_images: int = 2048,
    metrics: Optional[dict[str, Any]] = None,
    lpips_model: torch.nn.Module | None = None,
    fid_tmp_dir: Optional[str | Path] = None,
    fid_cache_root: Optional[str | Path] = None,
    fid_real_cache_name: Optional[str] = None,
    fid_samples_find_deep: bool = False,
) -> dict[str, float]:
    if vae is None:
        return {}
    metrics = metrics or {}
    want_rfid = bool(metrics.get("rfid", False))
    want_psnr = bool(metrics.get("psnr", False))
    want_lpips = bool(metrics.get("lpips", False))
    if not (want_rfid or want_psnr or want_lpips):
        return {}
    if num_images <= 0:
        return {}
    if loader is None:
        raise ValueError(
            "VAE reconstruction evaluation requires a loader. "
            "Configure cfg.data.val.loader or rely on the training-loader fallback."
        )
    if want_lpips and lpips_model is None:
        raise ValueError("VAE LPIPS evaluation requested but no LPIPS model was provided.")

    distributed_eval = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    world_size = dist.get_world_size() if distributed_eval else 1
    rank = dist.get_rank() if distributed_eval else 0

    local_target = int(num_images)
    local_offset = 0
    if distributed_eval:
        base = int(num_images) // world_size
        remainder = int(num_images) % world_size
        local_target = base + (1 if rank < remainder else 0)
        local_offset = rank * base + min(rank, remainder)

    vae_module = unwrap_model(vae)
    vae_was_training = bool(getattr(vae_module, "training", False))
    vae_module.eval()
    vae_dtype = next(vae_module.parameters()).dtype

    psnr_sum = 0.0
    lpips_sum = 0.0
    total_count = 0

    rfid_root: Path | None = None
    own_tmp = False
    recon_dir: Path | None = None
    real_dir: Path | None = None
    if want_rfid:
        if fid_tmp_dir is None:
            if distributed_eval:
                tmp_root_str = tempfile.mkdtemp(prefix="vae_rfid_") if rank == 0 else ""
                tmp_root_payload = [tmp_root_str]
                dist.broadcast_object_list(tmp_root_payload, src=0)
                rfid_root = Path(tmp_root_payload[0])
                own_tmp = rank == 0
            else:
                rfid_root = Path(tempfile.mkdtemp(prefix="vae_rfid_"))
                own_tmp = True
        else:
            rfid_root = Path(fid_tmp_dir) / "vae_rfid"
        recon_dir = rfid_root / "recon"
        real_dir = rfid_root / "real"
        if rank == 0:
            _reset_eval_image_dir(recon_dir)
            _reset_eval_image_dir(real_dir)
        if distributed_eval:
            dist.barrier()

    for batch in loader:
        images = _extract_images_from_batch(batch)
        images = images.to(device=device, dtype=vae_dtype)
        if images.ndim != 4:
            raise ValueError(f"Expected image tensor of shape (B,C,H,W), got {tuple(images.shape)}.")

        remaining = int(local_target - total_count)
        if remaining <= 0:
            break
        if images.size(0) > remaining:
            images = images[:remaining]

        posterior = vae_module.encode(images)
        latents = posterior.mode()
        reconstructions = vae_module.decode(latents).float()

        originals_norm = images.float().clamp(-1.0, 1.0)
        recon_norm = reconstructions.clamp(-1.0, 1.0)
        originals_unit = ((originals_norm + 1.0) * 0.5).clamp(0.0, 1.0)
        recon_unit = ((recon_norm + 1.0) * 0.5).clamp(0.0, 1.0)

        batch_size = int(originals_norm.size(0))
        if batch_size <= 0:
            continue

        if want_psnr:
            mse_per_image = F.mse_loss(recon_unit, originals_unit, reduction="none").flatten(1).mean(dim=1)
            psnr_per_image = -10.0 * torch.log10(torch.clamp(mse_per_image, min=1.0e-10))
            psnr_sum += float(psnr_per_image.sum().item())

        if want_lpips and lpips_model is not None:
            lpips_input_real = originals_norm
            lpips_input_recon = recon_norm
            channels = lpips_input_real.shape[1]
            if channels == 1:
                lpips_input_real = lpips_input_real.repeat(1, 3, 1, 1)
                lpips_input_recon = lpips_input_recon.repeat(1, 3, 1, 1)
            elif channels != 3:
                raise ValueError(
                    "LPIPS evaluation only supports 1-channel or 3-channel images. "
                    f"Received {channels} channels."
                )
            lpips_values = lpips_model(lpips_input_recon, lpips_input_real)
            lpips_values = lpips_values.view(batch_size, -1).mean(dim=1)
            lpips_sum += float(lpips_values.sum().item())

        if want_rfid and recon_dir is not None and real_dir is not None:
            width = max(6, len(str(max(0, num_images - 1))))
            for idx in range(batch_size):
                image_idx = local_offset + total_count + idx
                file_name = f"{image_idx:0{width}d}.png"
                _save_image_tensor_unit(recon_unit[idx], recon_dir / file_name)
                _save_image_tensor_unit(originals_unit[idx], real_dir / file_name)

        total_count += batch_size
        if total_count >= local_target:
            break

    global_count = total_count
    global_psnr_sum = psnr_sum
    global_lpips_sum = lpips_sum
    if distributed_eval:
        reduction = torch.tensor(
            [
                float(total_count),
                float(psnr_sum) if want_psnr else 0.0,
                float(lpips_sum) if want_lpips else 0.0,
            ],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(reduction, op=dist.ReduceOp.SUM)
        global_count = int(reduction[0].item())
        global_psnr_sum = float(reduction[1].item())
        global_lpips_sum = float(reduction[2].item())

    output: dict[str, float] = {}
    if global_count > 0:
        if want_psnr:
            output["psnr"] = global_psnr_sum / float(global_count)
        if want_lpips:
            output["lpips"] = global_lpips_sum / float(global_count)
    else:
        if want_psnr:
            output["psnr"] = float("nan")
        if want_lpips:
            output["lpips"] = float("nan")

    if want_rfid and recon_dir is not None and real_dir is not None:
        if distributed_eval:
            dist.barrier()
        rfid_value = float("nan")
        if global_count <= 0:
            rfid_value = float("nan")
        else:
            if rank == 0:
                metrics_fid = fid_eval.evaluate_fid_paths(
                    generated_path=recon_dir,
                    real_dataset_path=real_dir,
                    cache_root=fid_cache_root,
                    real_cache_name=fid_real_cache_name,
                    samples_find_deep=bool(fid_samples_find_deep),
                )
                rfid_value = metrics_fid.get("frechet_inception_distance", float("nan"))
        if distributed_eval:
            rfid_tensor = torch.tensor([rfid_value], device=device, dtype=torch.float64)
            dist.broadcast(rfid_tensor, src=0)
            rfid_value = float(rfid_tensor.item())
        output["rfid"] = rfid_value

    if distributed_eval:
        dist.barrier()
    if own_tmp and rfid_root is not None:
        try:
            shutil.rmtree(rfid_root)
        except OSError:
            pass
    if distributed_eval:
        dist.barrier()

    if vae_was_training:
        vae_module.train()
    return output
