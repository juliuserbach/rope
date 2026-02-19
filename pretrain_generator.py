"""
Entry point for generator pre-training experiments.
Uses Hydra to compose hierarchical configuration files under the config/ tree.
"""
import math
import os
import time
import tempfile
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image
from tqdm import tqdm
import wandb
from PIL import Image
from hydra.utils import instantiate, to_absolute_path

from x_transformers.attend import Intermediates
from ema_pytorch import EMA

from src.model_factory import build_generator_from_cfg, inject_generator_defaults, resolve_model_meta
from src.vae import AutoencoderKL
from src.utils import (
    decode,
    get_vae_scale_factor,
    prefill_sudoku_history,
)
from src import fid_eval
from src.policy import RandomPlanner
from src.greedy_sudoku_policy import GreedySudokuPlanner
from src.combined_generator import CombinedGenerator
from src.discriminator import PatchDiscriminator
from src import mnist_sudoku_evaluation
from src.visualization import build_attention_heatmaps, save_attention_heatmap
from src.training import (
    init_distributed,
    reduce_tensor,
    average_gradients,
    unwrap_model,
    make_amp_context,
    setup_wandb,
    select_model_for_eval,
    load_ema_state,
    set_seed,
)
from src.training.scheduling import configure_scheduler, step_scheduler_on_step, step_scheduler_on_epoch
from src.patch_utils import (
    parameter_breakdown,
    sample_permutations,
    gather_by_permutation,
    scatter_to_canonical,
    resolve_sudoku_given_numbers,
    resolve_log_eval_given_numbers,
)
from src.losses.vae_losses import (
    compute_kl_loss,
    compute_kl_beta,
    maybe_build_lpips,
    resolve_training_phase,
)
from src.losses.gan_losses import (
    set_requires_grad,
    compute_generator_adv_loss,
    compute_discriminator_adv_loss,
    compute_adaptive_gan_weight,
    resolve_vae_last_layer_parameter,
)

WandbRun = Any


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


def _encode_for_generator(
    vae_module: torch.nn.Module,
    images: torch.Tensor,
    *,
    vae_scale_factor: float,
    use_mode: bool,
) -> torch.Tensor:
    posterior = vae_module.encode(images)
    latents = posterior.mode() if use_mode else posterior.sample()
    return latents * vae_scale_factor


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
                    # Reconstruction targets change every eval call; disable cache to
                    # avoid stale real-feature reuse when a fixed tmp directory is used.
                    cache_root=None,
                    real_cache_name=None,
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


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader | None,
    device: torch.device,
    *,
    num_images: int = 50000,
    vae: AutoencoderKL | None = None,
    real_dataset_path: Optional[Path] = None,
    metrics: Optional[dict[str, float]] = None,
    img_height: int = 256,
    img_width: int = 256,
    batch_size: int = 64,
    online_encoding: bool = False,
    online_encoding_use_mode: bool = True,
    vae_scale_factor: float = 1.0,
    fid_tmp_dir: Optional[str | Path] = None,
    fid_cache_root: Optional[str | Path] = None,
    fid_real_cache_name: Optional[str] = None,
    fid_samples_find_deep: bool = False,
    fid_distributed: bool = True,
    given_sudoku_numbers: Optional[Iterable[int | Sequence[int]]] = None,
) -> dict[str, float]:
    metrics = metrics or {}
    vae_module = unwrap_model(vae) if isinstance(vae, torch.nn.Module) else vae
    vae_was_training = bool(getattr(vae_module, "training", False)) if vae_module is not None else False
    if vae_module is not None:
        vae_module.eval()
    distributed_eval = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    rank = dist.get_rank() if distributed_eval else 0
    want_fid_metrics = bool(metrics.get("fid", False)) or bool(
        metrics.get("inception_score", False)
    )
    run_distributed_fid = distributed_eval and bool(fid_distributed) and want_fid_metrics
    if distributed_eval and rank != 0 and not run_distributed_fid:
        # Skip non-main ranks when there is no distributed FID/IS work.
        if vae_module is not None and vae_was_training:
            vae_module.train()
        return {}
    model_was_training = bool(getattr(model, "training", False))
    model.eval()
    model = unwrap_model(model)
    # combo = CombinedGenerator(planner=GreedySudokuPlanner(metrics["accuracy"], device, patch_size=model.patch_size, grid_size=9, vae=vae), generator=model)
    combo = CombinedGenerator(planner=RandomPlanner(), generator=model)
    # evaluate different metrics if available 
    # supported metrics: [FID, Inception Score]
    metrics_dict = {}
    if "fid" in metrics or "inception_score" in metrics:
        if metrics["fid"] or metrics["inception_score"]:
            _metrics = fid_eval.evaluate_fid_combined(
                planner=RandomPlanner(),
                generator=model,
                vae=vae_module,
                device=device,
                num_images=num_images,
                batch_size=batch_size,
                num_classes=model.n_classes,
                tmp_dir=fid_tmp_dir,
                real_dataset_path=real_dataset_path,
                want_fid=bool(metrics["fid"]),
                want_inception_score=bool(metrics["inception_score"]),
                cache_root=fid_cache_root,
                real_cache_name=fid_real_cache_name,
                samples_find_deep=bool(fid_samples_find_deep),
                distributed_mode=bool(run_distributed_fid),
            )
            metrics_dict["fid"] = _metrics.get("frechet_inception_distance", float("nan"))
            metrics_dict["inception_score_mean"] = _metrics.get("inception_score_mean", float("nan"))
            metrics_dict["inception_score_std"] = _metrics.get("inception_score_std", float("nan"))
    if distributed_eval and rank != 0:
        # FID/IS metrics are synchronized inside fid_eval; keep non-main ranks
        # out of rank-0-only evaluation work below.
        if model_was_training:
            model.train()
        if vae_module is not None and vae_was_training:
            vae_module.train()
        return metrics_dict
    if "accuracy" in metrics:
        if loader is None:
            raise ValueError(
                "Sudoku accuracy evaluation requires a validation loader. "
                "Set cfg.data.val.loader or remove 'accuracy' from eval_metrics."
            )
        if given_sudoku_numbers is None:
            raise ValueError(
                "Sudoku accuracy evaluation requires cfg.data.given_numbers to be set."
            )
        if isinstance(given_sudoku_numbers, int):
            given_numbers_list: Iterable[int | Sequence[int]] = [given_sudoku_numbers]
        else:
            given_numbers_list = given_sudoku_numbers
        # evaluate accuracy over different number of given sudoku numbers
        # n_given = [0, 45, 65, 75]
        # compute sudoku accuracy
        mnist_sudoku_evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(classifier_path=metrics["accuracy"], device=device)
        # iterate over loader and compute accuracy
        metrics_dict["accuracy"] = {}
        for given_numbers in given_numbers_list:
            valid_list = []
            print(f"Evaluating Sudoku accuracy with {given_numbers} given numbers...")
            progress_bar = tqdm(total=len(loader), desc=f"Evaluating Sudoku accuracy with {given_numbers} given numbers")
            for batch in loader:
                images, labels = batch
                images = images.to(device=device)
                batch_size = images.size(0)
                labels = labels.to(device=device) if labels is not None else None
                if not isinstance(given_numbers, int):
                    # sample a single count from the range and use it for the whole batch
                    given_numbers_value = int(
                        torch.randint(given_numbers[0], given_numbers[1] + 1, (1,), device=device).item()
                    )
                else:
                    given_numbers_value = given_numbers
                if online_encoding and vae_module is not None:
                    with torch.no_grad():
                        images = _encode_for_generator(
                            vae_module,
                            images,
                            vae_scale_factor=vae_scale_factor,
                            use_mode=online_encoding_use_mode,
                        )
                permutation = sample_permutations(batch_size, model.N_patches, device)
                history, history_idx, _, mask = prefill_sudoku_history(
                    patch_tokens=model.patchify(images.contiguous(), 1),
                    num_given=given_numbers_value,
                    img_size=img_height,
                    patch_size=1,
                    device=device,
                    permutation=permutation,
                    require_uniform=True,
                )
                history_latent = model.to_latent(history)
                initial_state = (history, history_latent, history_idx, mask, labels)
                generated, _, _, _ = combo.sample(
                    batch_size=batch_size,
                    greedy=False,
                    initial_state=initial_state,
                )

                if vae_module is not None:
                    recon = decode(vae_module, generated, output_range="unit")
                else:
                    recon = generated.clamp(-1.0, 1.0)
                    recon = (recon + 1.0) * 0.5
                pred_digits = mnist_sudoku_evaluator.classify_digits(recon)
                valid = mnist_sudoku_evaluator.is_valid_sudoku(pred_digits).float() # size B, 
                valid_list.append(valid)
                progress_bar.update(1)
            accuracy = torch.cat(valid_list, dim=0).mean().item()
            metrics_dict["accuracy"][ str(given_numbers) ] = accuracy

    if model_was_training:
        model.train()
    if vae_module is not None and vae_was_training:
        vae_module.train()
    return metrics_dict

@torch.no_grad()
def log_eval_samples(
    global_step: int,
    model: torch.nn.Module,
    vae: AutoencoderKL | None,
    device: torch.device,
    num_patches: int,
    dim_patch: int,
    patch_size: int,
    img_size: int,
    save_dir: Path,
    num_classes: int | None = None,
    batch: tuple[torch.Tensor, Optional[torch.Tensor]] | None = None,
    num_images: int = 4,
    batch_size: int = 4,
    amp_context: Callable[[], Any] | None = None,
    wandb_run: Optional[WandbRun] = None,
    latent_mode: bool = False,
    online_encoding: bool = False,
    online_encoding_use_mode: bool = True,
    vae_scale_factor: float = 1.0,
    given_sudoku_numbers: int | None = None,
    log_attention_heatmaps: bool = False,
    sudoku_evaluator: mnist_sudoku_evaluation.MNISTSudokuEvaluation | None = None,
) -> None:
    if save_dir is None:
        return
    vae_module = unwrap_model(vae) if isinstance(vae, torch.nn.Module) else vae
    vae_was_training = bool(getattr(vae_module, "training", False)) if vae_module is not None else False
    if vae_module is not None:
        vae_module.eval()
    
    # sample deterministic labels if using class conditioning if num_classes is
    if num_classes is not None and num_classes > 0:
        labels = torch.arange(num_classes, device=device).repeat(math.ceil(num_images / num_classes))[:num_images]
    else:
        labels = None

    use_class_conditioning = getattr(model, "use_class_conditioning", True)
    if labels is not None:
        labels = labels.to(device=device, dtype=torch.long)
    elif use_class_conditioning:
        raise ValueError("Class conditioning enabled but dataset did not provide labels.")
    was_training = model.training
    model.eval()
    model = unwrap_model(model)
    combo = CombinedGenerator(planner=RandomPlanner(), generator=model)
    grid_side = img_size // patch_size

    param_dtype = next(model.parameters()).dtype
    generated_images: torch.Tensor | None = None
    attention_records: dict | None = None
    given_cell_mask: torch.Tensor | None = None
    request_cell_mask = (
        sudoku_evaluator is not None
        and given_sudoku_numbers is not None
        and batch is not None
    )
    history: torch.Tensor | None = None
    history_idx: torch.Tensor | None = None
    history_latent: torch.Tensor | None = None
    mask: torch.Tensor | None = None

    if given_sudoku_numbers is not None and batch is not None:
        images, _ = batch
        batch_size = images.size(0)
        patch_source = images.to(device=device, dtype=param_dtype)
        permutation = sample_permutations(batch_size, num_patches, device)
        history, history_idx, history_mask, mask = prefill_sudoku_history(
            patch_tokens=model.patchify(patch_source.contiguous(), patch_size),
            num_given=given_sudoku_numbers,
            img_size=img_size,
            patch_size=patch_size,
            device=device,
            permutation=permutation,
            require_uniform=True,
        )
        history_latent = model.to_latent(history)
        if request_cell_mask:
            given_cell_mask_flat = torch.zeros(
                batch_size, num_patches, dtype=torch.bool, device=device
            )
            if history_mask.numel() > 0 and history_idx.numel() > 0:
                batch_idx, step_idx = history_mask.nonzero(as_tuple=True)
                given_cell_mask_flat[batch_idx, history_idx[batch_idx, step_idx]] = True
            given_cell_mask = given_cell_mask_flat.view(batch_size, 9, 9)

    context_factory = amp_context or nullcontext
    with context_factory():
        if (
            history is not None
            and history_idx is not None
            and history_latent is not None
            and mask is not None
        ):
            initial_state = (history, history_latent, history_idx, mask, labels)
            generated_images, _, _, attention_records = combo.sample(
                batch_size=batch_size,
                greedy=False,
                initial_state=initial_state,
                log_attention=log_attention_heatmaps,
            )
        else:
            generated_images, _, _, attention_records = combo.sample(
                batch_size=batch_size,
                condition=labels,
                greedy=False,
                log_attention=log_attention_heatmaps,
            )

    recon = generated_images
    
    if was_training:
        model.train()

    num_to_save = min(num_images, batch_size)
    if num_to_save == 0:
        return

    save_dir_step = save_dir / f"step_{global_step:06d}"
    save_dir_step.mkdir(parents=True, exist_ok=True)

    uses_vae = latent_mode and vae_module is not None
    dataset_in_latent_space = latent_mode and not online_encoding
    originals: torch.Tensor | None = None
    originals_latent: torch.Tensor | None = None

    if uses_vae:
        if batch is not None:
            images, _ = batch
            originals_latent = images.to(device=device, dtype=param_dtype)
            # Batches may already be latents (pre-encoded by caller) even when
            # online_encoding is true. Only encode if shape indicates pixel inputs.
            batch_looks_like_latents = dataset_in_latent_space or (
                originals_latent.shape[1:] == recon.shape[1:]
            )
            if not batch_looks_like_latents:
                originals_latent = _encode_for_generator(
                    vae_module,
                    originals_latent,
                    vae_scale_factor=vae_scale_factor,
                    use_mode=online_encoding_use_mode,
                )
            originals = decode(vae_module, originals_latent, output_range="unit").cpu()

        reconstructions = decode(vae_module, recon, output_range="unit").cpu().clone()
    else:
        # sanity check patchify and unpatchify
        if batch is not None:
            images, _ = batch
            images = images.to(device=device, dtype=param_dtype)

            original_patches = model.patchify(images.contiguous(), patch_size)
            originals = model.unpatchify(original_patches, patch_size, img_size, img_size).cpu().clone()
            originals = originals.add(1.0).mul_(0.5).clamp_(0.0, 1.0)
        
        reconstructions = recon.cpu().clone()
        reconstructions = reconstructions.clamp_(0.0, 1.0)

    violation_visuals_cpu: torch.Tensor | None = None
    if (
        sudoku_evaluator is not None
        and given_sudoku_numbers is not None
        and given_cell_mask is not None
    ):
        recon_for_eval = reconstructions.to(device=device)
        if originals_latent is None:
            raise RuntimeError(
                "Latent classifier requested but originals are not available in latent space."
            )
        recon_latents = recon.to(device=device)
        originals_for_eval = originals_latent.to(
            device=device, dtype=recon_latents.dtype
        )

        mask = given_cell_mask.to(device=device)
        pred_digits = sudoku_evaluator.classify_latents(recon_latents)
        original_digits = sudoku_evaluator.classify_latents(originals_for_eval)
        givens_grid = torch.zeros_like(original_digits)
        givens_grid[mask] = original_digits[mask]
        violation_visuals_cpu = sudoku_evaluator.visualize_predictions(
            recon_for_eval,
            pred_digits,
            givens_grid,
        ).cpu()

    logged_images: list[wandb.Image] | None = [] if wandb_run is not None else None
    attention_logged_images: list[wandb.Image] | None = (
        [] if (wandb_run is not None and log_attention_heatmaps) else None
    )
    for idx in range(num_to_save):
        panels: list[torch.Tensor] = []
        if batch is not None and originals is not None:
            # expand to 1 channel to 3 channels if needed
            originals_ = originals[idx].expand(3, -1, -1)
            panels.append(originals_)
        if violation_visuals_cpu is not None:
            panels.append(violation_visuals_cpu[idx])
        else:
            panels.append(reconstructions[idx].expand(3, -1, -1))
        comparison = torch.stack(panels, dim=0)
        sample_path = save_dir_step / f"sample_{idx:02d}.png"
        save_image(comparison, sample_path, nrow=len(panels))
        if logged_images is not None:
            logged_images.append(wandb.Image(str(sample_path)))

    print(f"[Eval] Saved {num_to_save} sample pairs to {save_dir_step}")

    heatmaps_saved = 0
    if log_attention_heatmaps and attention_records is not None:
        heatmap_dir = save_dir_step / "attention"
        for source, record in attention_records.items():
            heatmaps = record.get("heatmaps", None)
            if not heatmaps:
                continue
            query_indices = record.get("query_indices", None)
            title_prefix = record.get("title_prefix", f"{source.title()} attention")
            heatmap_dir.mkdir(parents=True, exist_ok=True)
            available = min(num_to_save, len(heatmaps))
            for idx in range(available):
                heatmap = heatmaps[idx]
                query_idx_val = None
                if query_indices is not None and idx < len(query_indices):
                    query_idx_val = int(query_indices[idx].item())
                    row = query_idx_val // grid_side
                    col = query_idx_val % grid_side
                    title = f"{title_prefix} | patch {query_idx_val} ({row}, {col})"
                else:
                    title = title_prefix
                heatmap_path = heatmap_dir / f"sample_{idx:02d}_{source}_attention.png"
                save_attention_heatmap(
                    heatmap,
                    heatmap_path,
                    title,
                    grid_side=grid_side,
                    query_idx=query_idx_val,
                )
                heatmaps_saved += 1
                if attention_logged_images is not None:
                    attention_logged_images.append(
                        wandb.Image(str(heatmap_path), caption=title)
                    )
        if heatmaps_saved:
            print(f"[Eval] Saved {heatmaps_saved} attention maps to {heatmap_dir}")

    if wandb_run is not None and logged_images:
        wandb_run.log({"eval/samples": logged_images}, step=global_step)
    if wandb_run is not None and attention_logged_images:
        wandb_run.log({"eval/attention": attention_logged_images}, step=global_step)
    if vae_module is not None and vae_was_training:
        vae_module.train()


@torch.no_grad()
def log_vae_reconstructions(
    *,
    global_step: int,
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    save_dir: Path,
    num_images: int = 4,
    wandb_run: Optional[WandbRun] = None,
) -> None:
    if save_dir is None:
        return
    if originals.ndim != 4 or reconstructions.ndim != 4:
        raise ValueError(
            "Expected originals and reconstructions to be rank-4 tensors (B,C,H,W); "
            f"got {tuple(originals.shape)} and {tuple(reconstructions.shape)}."
        )

    originals_cpu = originals.detach().float().cpu().clamp(-1.0, 1.0).add(1.0).mul_(0.5).clamp_(0.0, 1.0)
    recon_cpu = (
        reconstructions.detach().float().cpu().clamp(-1.0, 1.0).add(1.0).mul_(0.5).clamp_(0.0, 1.0)
    )

    num_to_save = min(
        int(num_images),
        int(originals_cpu.shape[0]),
        int(recon_cpu.shape[0]),
    )
    if num_to_save <= 0:
        return

    save_dir_step = save_dir / "vae_recon" / f"step_{global_step:06d}"
    save_dir_step.mkdir(parents=True, exist_ok=True)

    logged_images: list[wandb.Image] | None = [] if wandb_run is not None else None
    for idx in range(num_to_save):
        original = originals_cpu[idx]
        recon = recon_cpu[idx]
        if original.shape[0] == 1:
            original = original.expand(3, -1, -1)
        elif original.shape[0] > 3:
            original = original[:3]
        if recon.shape[0] == 1:
            recon = recon.expand(3, -1, -1)
        elif recon.shape[0] > 3:
            recon = recon[:3]
        comparison = torch.stack([original, recon], dim=0)
        sample_path = save_dir_step / f"sample_{idx:02d}.png"
        save_image(comparison, sample_path, nrow=2)
        if logged_images is not None:
            logged_images.append(
                wandb.Image(str(sample_path), caption="original | reconstruction")
            )

    print(f"[Eval] Saved {num_to_save} VAE reconstruction pairs to {save_dir_step}")
    if wandb_run is not None and logged_images:
        wandb_run.log({"eval/vae_recon": logged_images}, step=global_step)

@hydra.main(config_path="config", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    # Display the fully-resolved configuration for quick inspection.
    dist_timeout_seconds = int(getattr(cfg.trainer, "distributed_timeout_seconds", 7200))
    distributed, rank, world_size, local_rank = init_distributed(
        timeout_seconds=dist_timeout_seconds
    )
    is_main_process = rank == 0

    inject_generator_defaults(cfg.model)

    if is_main_process:
        print(OmegaConf.to_yaml(cfg, resolve=True))

    requested_device = str(getattr(cfg, "device", "cuda"))
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        if requested_device.startswith("cuda"):
            if torch.cuda.is_available():
                device = torch.device(requested_device)
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(requested_device)

    seed = getattr(getattr(cfg, "run", None), "seed", None)
    if seed is not None:
        torch.manual_seed(seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + rank)

    precision = str(getattr(cfg.trainer, "precision", "fp32")).lower()
    amp_context = make_amp_context(device, precision)
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    if cfg.logging is not None:
        wandb_run = setup_wandb(
            cfg.logging,
            resolved_cfg,
            is_main_process=is_main_process,
        )
    else:
        wandb_run = None

    checkpoint_cfg = None
    ckpt_dir = None
    if isinstance(cfg.trainer, DictConfig) and "checkpoint" in cfg.trainer:
        checkpoint_cfg = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)
        if checkpoint_cfg.get("enabled", True):
            ckpt_dir = Path(checkpoint_cfg.get("dir", "checkpoints")).expanduser().resolve()
        else:
            checkpoint_cfg = None

    meta = resolve_model_meta(cfg.model)
    img_size = meta["img_size"]
    patch_size = meta["patch_size"]
    num_patches = meta["num_patches"]
    dim_patch = meta["dim_patch"]
    dim_latent = meta["dim_latent"]
    img_channels = meta["img_channels"]
    use_class_conditioning = meta["use_class_conditioning"]

    samples_dir = Path(cfg.run.output_dir) / "eval_samples"
    sudoku_evaluator: mnist_sudoku_evaluation.MNISTSudokuEvaluation | None = None
    eval_metrics_cfg = getattr(cfg.trainer, "eval_metrics", None)
    eval_metrics_raw = (
        OmegaConf.to_container(eval_metrics_cfg, resolve=True)
        if eval_metrics_cfg is not None
        else {}
    )
    eval_metrics = dict(eval_metrics_raw) if isinstance(eval_metrics_raw, dict) else {}
    classifier_path = eval_metrics.get("accuracy")
    if classifier_path:
        resolved_classifier_path = to_absolute_path(str(classifier_path))
        sudoku_evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
            classifier_path=resolved_classifier_path,
            device=device,
        )
    generator_eval_metric_keys = ("fid", "inception_score", "accuracy")
    generator_eval_enabled = any(bool(eval_metrics.get(key, False)) for key in generator_eval_metric_keys)
    num_vae_eval_images = int(
        getattr(cfg.trainer, "num_vae_eval_images", getattr(cfg.trainer, "num_fid_eval_images", 2048))
    )
    num_rfid_eval_images = int(
        getattr(
            cfg.trainer,
            "num_rfid_eval_images",
            getattr(cfg.trainer, "num_fid_eval_images", 50000),
        )
    )
    vae_eval_enabled = (
        (bool(eval_metrics.get("rfid", False)) and num_rfid_eval_images > 0)
        or (
            (bool(eval_metrics.get("psnr", False)) or bool(eval_metrics.get("lpips", False)))
            and num_vae_eval_images > 0
        )
    )
    vae_eval_lpips_net = str(getattr(cfg.trainer, "vae_eval_lpips_net", "alex"))
    num_eval_images = int(getattr(cfg.trainer, "num_eval_samples", 4))
    eval_interval_value = getattr(cfg.trainer, "eval_interval", 0)
    eval_interval = int(eval_interval_value)
    if eval_interval <= 0:
        eval_interval = None

    log_img_interval_value = getattr(cfg.trainer, "log_img_interval", None)
    if log_img_interval_value is None:
        log_img_interval = eval_interval
    else:
        log_img_interval = int(log_img_interval_value)
        if log_img_interval <= 0:
            log_img_interval = None
    log_attention_heatmaps = bool(getattr(cfg.trainer, "log_attention_heatmaps", False))
    training_mode = str(getattr(cfg.trainer, "training_mode", "generator_only")).lower()
    supported_training_modes = {"generator_only", "vae_only", "joint", "vae_then_joint"}
    if training_mode not in supported_training_modes:
        raise ValueError(
            f"Unsupported trainer.training_mode '{training_mode}'. "
            f"Choose from {sorted(supported_training_modes)}."
        )
    vae_pretrain_steps = int(getattr(cfg.trainer, "vae_pretrain_steps", 0))
    if training_mode == "vae_then_joint" and vae_pretrain_steps < 0:
        raise ValueError("trainer.vae_pretrain_steps must be >= 0.")
    joint_train_through_vae = bool(getattr(cfg.trainer, "joint_train_through_vae", False))
    joint_generator_weight = float(getattr(cfg.trainer, "joint_generator_weight", 1.0))
    joint_vae_weight = float(getattr(cfg.trainer, "joint_vae_weight", 1.0))
    mode_uses_generator = training_mode in {"generator_only", "joint", "vae_then_joint"}
    mode_trains_vae = training_mode in {"vae_only", "joint", "vae_then_joint"}

    loss_cfg_raw = OmegaConf.to_container(getattr(cfg.trainer, "loss", None), resolve=True)
    loss_cfg = dict(loss_cfg_raw) if isinstance(loss_cfg_raw, dict) else {}
    recon_type = str(loss_cfg.get("recon_type", "l1")).lower()
    if recon_type not in {"l1", "mse"}:
        raise ValueError("trainer.loss.recon_type must be 'l1' or 'mse'.")
    recon_weight = float(loss_cfg.get("recon_weight", 1.0))
    lpips_weight = float(loss_cfg.get("lpips_weight", 0.0))
    lpips_net = str(loss_cfg.get("lpips_net", "alex"))
    kl_beta_base = float(loss_cfg.get("kl_beta", 1.0))
    kl_beta_start = float(loss_cfg.get("kl_beta_start", 0.0))
    kl_warmup_steps = int(loss_cfg.get("kl_warmup_steps", 0))
    kl_free_bits = float(loss_cfg.get("kl_free_bits", 0.0))
    kl_normalize_spatial = bool(loss_cfg.get("kl_normalize_spatial", True))
    patchgan_cfg = loss_cfg.get("patchgan", {})
    if not isinstance(patchgan_cfg, dict):
        raise TypeError("trainer.loss.patchgan must resolve to a mapping.")
    patchgan_enabled = bool(patchgan_cfg.get("enabled", False))
    patchgan_weight = float(patchgan_cfg.get("weight", 0.0))
    patchgan_disc_factor = float(patchgan_cfg.get("disc_factor", 1.0))
    patchgan_start_step = int(patchgan_cfg.get("start_step", 0))
    patchgan_loss_type = str(patchgan_cfg.get("loss_type", "hinge")).lower()
    patchgan_use_sigmoid_output = bool(patchgan_cfg.get("use_sigmoid_output", False))
    patchgan_use_adaptive_weight = bool(patchgan_cfg.get("adaptive_weight", False))
    patchgan_adaptive_include_kl = bool(patchgan_cfg.get("adaptive_include_kl", False))
    patchgan_adaptive_eps = float(patchgan_cfg.get("adaptive_eps", 1.0e-4))
    patchgan_adaptive_min = float(patchgan_cfg.get("adaptive_min", 0.0))
    patchgan_adaptive_max = float(patchgan_cfg.get("adaptive_max", 1.0e4))
    patchgan_hidden_channels = int(patchgan_cfg.get("hidden_channels", 512))
    patchgan_depth = int(patchgan_cfg.get("depth", 6))
    patchgan_cond_channels = int(patchgan_cfg.get("cond_channels", 0))
    patchgan_use_spectral_norm = bool(patchgan_cfg.get("use_spectral_norm", True))
    patchgan_in_channels = int(patchgan_cfg.get("in_channels", 3))
    patchgan_lr = float(patchgan_cfg.get("lr", getattr(cfg.trainer, "vae_lr", cfg.optim.lr)))
    patchgan_weight_decay = float(
        patchgan_cfg.get("weight_decay", getattr(cfg.trainer, "vae_weight_decay", cfg.optim.weight_decay))
    )
    patchgan_eps = float(patchgan_cfg.get("eps", cfg.optim.eps))
    patchgan_betas_raw = patchgan_cfg.get("betas", cfg.optim.betas)
    if patchgan_betas_raw is None:
        patchgan_betas_raw = cfg.optim.betas
    patchgan_betas = tuple(float(beta) for beta in patchgan_betas_raw)
    if len(patchgan_betas) != 2:
        raise ValueError("trainer.loss.patchgan.betas must contain exactly two values.")
    if patchgan_loss_type not in {"hinge", "bce"}:
        raise ValueError("trainer.loss.patchgan.loss_type must be either 'hinge' or 'bce'.")
    if patchgan_loss_type == "hinge" and patchgan_use_sigmoid_output:
        raise ValueError("Hinge GAN loss requires unsquashed discriminator outputs (use_sigmoid_output=false).")
    if patchgan_disc_factor < 0.0:
        raise ValueError("trainer.loss.patchgan.disc_factor must be >= 0.")
    if patchgan_adaptive_eps <= 0.0:
        raise ValueError("trainer.loss.patchgan.adaptive_eps must be > 0.")
    if patchgan_adaptive_min < 0.0:
        raise ValueError("trainer.loss.patchgan.adaptive_min must be >= 0.")
    if patchgan_adaptive_max <= 0.0 or patchgan_adaptive_max < patchgan_adaptive_min:
        raise ValueError(
            "trainer.loss.patchgan.adaptive_max must be > 0 and >= trainer.loss.patchgan.adaptive_min."
        )
    patchgan_active = patchgan_enabled and patchgan_weight > 0.0
    if patchgan_enabled and patchgan_weight <= 0.0:
        raise ValueError("trainer.loss.patchgan.weight must be > 0 when patchgan.enabled=true.")
    if patchgan_active and not mode_trains_vae:
        raise ValueError("PatchGAN is only valid when the active training mode optimizes the VAE.")

    model: torch.nn.Module | None = None
    ema_model: EMA | None = None
    vae_ema_model: EMA | None = None
    if mode_uses_generator:
        model, _ = build_generator_from_cfg(cfg.model, device=device)
        ema_model = EMA(
            model,
            beta=getattr(cfg.trainer, "ema_decay", 0.9999),
            update_after_step=100,
            update_every=10,
            include_online_model=False,
        )

        model_param_stats = parameter_breakdown(model, head_attr_names=("flow_head",))
        if is_main_process:
            print(
                "[Params] Generator total: "
                f"{model_param_stats['total'] / 1e6:.2f}M "
                f"(trainable: {model_param_stats['trainable'] / 1e6:.2f}M)"
            )
            print(
                "[Params] Generator flow head: "
                f"{model_param_stats['head_total'] / 1e6:.2f}M "
                f"(trainable: {model_param_stats['head_trainable'] / 1e6:.2f}M)"
            )
            print(
                "[Params] Generator non-flow: "
                f"{model_param_stats['non_head_total'] / 1e6:.2f}M "
                f"(trainable: {model_param_stats['non_head_trainable'] / 1e6:.2f}M)"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "model_params/generator_total": model_param_stats["total"],
                        "model_params/generator_trainable": model_param_stats["trainable"],
                        "model_params/generator_flow_head_total": model_param_stats["head_total"],
                        "model_params/generator_flow_head_trainable": model_param_stats[
                            "head_trainable"
                        ],
                        "model_params/generator_non_flow_total": model_param_stats[
                            "non_head_total"
                        ],
                        "model_params/generator_non_flow_trainable": model_param_stats[
                            "non_head_trainable"
                        ],
                    },
                    step=0,
                )
    latent_mode = bool(getattr(cfg, "latent", False))
    online_encoding = bool(getattr(cfg.trainer, "online_encoding", False))
    online_encoding_use_mode = bool(getattr(cfg.trainer, "online_encoding_use_mode", True))
    if online_encoding and not latent_mode:
        raise ValueError("trainer.online_encoding=True requires cfg.latent=True.")
    if mode_trains_vae and latent_mode and not online_encoding:
        raise ValueError(
            "VAE training in latent mode requires trainer.online_encoding=True so input images are "
            "available for encode/decode reconstruction."
        )
    vae_cfg = getattr(cfg, "vae", None)
    vae = None
    vae_scale_factor = 1.0
    if vae_cfg is not None and bool(getattr(vae_cfg, "enabled", False)):
        vae_cfg_dict = OmegaConf.to_container(vae_cfg, resolve=True)
        if not isinstance(vae_cfg_dict, dict):
            raise TypeError("cfg.vae must resolve to a mapping when enabled.")
        vae_cfg_dict = dict(vae_cfg_dict)
        vae_cfg_dict.pop("enabled", None)
        vae = instantiate(OmegaConf.create(vae_cfg_dict))
        if not isinstance(vae, torch.nn.Module):
            raise TypeError("Instantiated VAE is not a torch.nn.Module.")
        vae.to(device)
        vae_scale_factor = get_vae_scale_factor(vae, default=0.2325)
        if mode_trains_vae:
            vae.train()
            for param in vae.parameters():
                param.requires_grad_(True)
        else:
            vae.eval()
            for param in vae.parameters():
                param.requires_grad_(False)
    if latent_mode and vae is None:
        raise ValueError("Latent mode enabled but no VAE configured.")
    if mode_trains_vae and vae is None:
        raise ValueError(
            "trainer.training_mode requires VAE optimization, but cfg.vae.enabled is false."
        )
    vae_ema_decay_raw = getattr(cfg.trainer, "vae_ema_decay", getattr(cfg.trainer, "ema_decay", 0.0))
    if vae_ema_decay_raw is None:
        vae_ema_decay_raw = 0.0
    vae_ema_decay = float(vae_ema_decay_raw)
    if mode_trains_vae and vae is not None and vae_ema_decay > 0.0:
        vae_ema_model = EMA(
            vae,
            beta=vae_ema_decay,
            update_after_step=100,
            update_every=10,
            include_online_model=False,
        )
    if vae is not None and is_main_process:
        vae_param_stats = parameter_breakdown(vae)
        print(
            "[Params] VAE total: "
            f"{vae_param_stats['total'] / 1e6:.2f}M "
            f"(trainable: {vae_param_stats['trainable'] / 1e6:.2f}M)"
        )
        if wandb_run is not None and mode_trains_vae:
            wandb_run.log(
                {
                    "model_params/vae_total": vae_param_stats["total"],
                    "model_params/vae_trainable": vae_param_stats["trainable"],
                },
                step=0,
            )
    discriminator: PatchDiscriminator | None = None
    if patchgan_active:
        if vae is None:
            raise ValueError("PatchGAN is enabled, but no VAE is configured.")
        discriminator = PatchDiscriminator(
            in_channels=patchgan_in_channels,
            cond_channels=patchgan_cond_channels,
            hidden_channels=patchgan_hidden_channels,
            depth=patchgan_depth,
            use_spectral_norm=patchgan_use_spectral_norm,
            use_sigmoid=patchgan_use_sigmoid_output,
        ).to(device)
        for param in discriminator.parameters():
            param.requires_grad_(True)
        if is_main_process:
            disc_params = sum(int(param.numel()) for param in discriminator.parameters())
            print(
                "[Params] Discriminator total: "
                f"{disc_params / 1e6:.2f}M (PatchGAN enabled)"
            )
            if wandb_run is not None:
                wandb_run.log({"model_params/discriminator_total": disc_params}, step=0)
    patchgan_last_layer: torch.nn.Parameter | None = None
    if patchgan_active and patchgan_use_adaptive_weight:
        if vae is None:
            raise ValueError("Adaptive PatchGAN weighting requires a configured VAE.")
        patchgan_last_layer = resolve_vae_last_layer_parameter(vae)
        if patchgan_last_layer is None:
            patchgan_use_adaptive_weight = False
            if is_main_process:
                print(
                    "[PatchGAN] Could not resolve VAE last layer for adaptive weighting; "
                    "falling back to fixed GAN weight."
                )
    lpips_model = maybe_build_lpips(weight=lpips_weight, net=lpips_net, device=device)
    vae_eval_lpips_model: torch.nn.Module | None = None
    if vae_eval_enabled and bool(eval_metrics.get("lpips", False)):
        if lpips_model is not None and lpips_net == vae_eval_lpips_net:
            vae_eval_lpips_model = lpips_model
        else:
            vae_eval_lpips_model = maybe_build_lpips(weight=1.0, net=vae_eval_lpips_net, device=device)
    if distributed and model is not None:
        ddp_kwargs: dict[str, Any] = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        find_unused = bool(getattr(cfg.trainer, "find_unused_parameters", False))
        ddp_kwargs["find_unused_parameters"] = find_unused
        model = DDP(model, **ddp_kwargs)

    train_dataset_cfg = OmegaConf.select(cfg.data, "train.dataset", default=None)
    if train_dataset_cfg is None:
        raise ValueError("cfg.data.train.dataset must be provided to build the training dataloader.")
    train_dataset = instantiate(train_dataset_cfg)

    val_dataset_cfg = OmegaConf.select(cfg.data, "val.dataset", default=None)
    val_dataset = instantiate(val_dataset_cfg) if val_dataset_cfg is not None else None

    if distributed:
        dist.barrier()

    def build_loader(
        dataset,
        loader_cfg,
        *,
        default_shuffle: bool,
        default_drop_last: bool,
        sampler: Optional[torch.utils.data.Sampler] = None,
    ) -> DataLoader:
        is_iterable_dataset = isinstance(dataset, torch.utils.data.IterableDataset)
        cfg_dict = OmegaConf.to_container(loader_cfg, resolve=True) if loader_cfg is not None else {}
        batch_size = cfg_dict.pop("batch_size", cfg.trainer.batch_size)
        shuffle = cfg_dict.pop("shuffle", default_shuffle)
        drop_last = cfg_dict.pop("drop_last", default_drop_last)
        num_workers = cfg_dict.pop("num_workers", cfg.trainer.num_workers)
        pin_memory = cfg_dict.pop("pin_memory", device.type == "cuda")
        collate_cfg = cfg_dict.pop("collate_fn", None)
        if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
            collate_fn = instantiate(collate_cfg)
        else:
            collate_fn = collate_cfg
        if collate_fn is not None:
            cfg_dict["collate_fn"] = collate_fn
        if is_iterable_dataset and "sampler" in cfg_dict:
            raise ValueError("IterableDataset does not support an external sampler.")
        if sampler is not None:
            if is_iterable_dataset:
                raise ValueError("IterableDataset does not support an external sampler.")
            shuffle = False
            cfg_dict["sampler"] = sampler
        if is_iterable_dataset:
            return DataLoader(
                dataset,
                batch_size=batch_size,
                drop_last=drop_last,
                num_workers=num_workers,
                pin_memory=pin_memory,
                **cfg_dict,
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            **cfg_dict,
        )

    train_loader_cfg = OmegaConf.select(cfg.data, "train.loader", default=None)
    train_sampler = None
    if distributed and not isinstance(train_dataset, torch.utils.data.IterableDataset):
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(seed) if seed is not None else 0,
        )

    train_loader = build_loader(
        train_dataset,
        train_loader_cfg,
        default_shuffle=True,
        default_drop_last=True,
        sampler=train_sampler,
    )

    # Only build a validation loader if a loader config is explicitly provided.
    # Otherwise keep `val_loader` as None so it can be passed through as a
    # placeholder to downstream evaluation code.
    val_loader_cfg = OmegaConf.select(cfg.data, "val.loader", default=None)
    val_loader = None
    if val_dataset is not None and is_main_process and val_loader_cfg is not None:
        val_loader = build_loader(
            val_dataset,
            val_loader_cfg,
            default_shuffle=False,
            default_drop_last=False,
        )
    vae_eval_loader = val_loader if val_loader is not None else train_loader
    if vae_eval_enabled:
        if val_dataset is not None and val_loader_cfg is not None:
            vae_eval_sampler = None
            if distributed and not isinstance(val_dataset, torch.utils.data.IterableDataset):
                vae_eval_sampler = DistributedSampler(
                    val_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=False,
                    seed=int(seed) if seed is not None else 0,
                )
            vae_eval_loader = build_loader(
                val_dataset,
                val_loader_cfg,
                default_shuffle=False,
                default_drop_last=False,
                sampler=vae_eval_sampler,
            )
        else:
            vae_eval_loader = train_loader
    if vae_eval_enabled and val_loader is None and is_main_process:
        print(
            "[Eval] cfg.data.val.loader not set; VAE metrics (rFID/PSNR/LPIPS) "
            "will use the training loader."
        )

    fid_reference_path = OmegaConf.select(cfg, "data.fid_dataset", default=None)
    print(f"FID reference dataset path: {fid_reference_path}")

    optimizer_param_groups: list[dict[str, Any]] = []
    if mode_uses_generator:
        if model is None:
            raise RuntimeError("Generator training mode is active but generator model is not initialized.")
        optimizer_param_groups.append({"params": model.parameters(), "lr": float(cfg.optim.lr)})
    vae_lr = float(getattr(cfg.trainer, "vae_lr", cfg.optim.lr))
    vae_weight_decay = float(getattr(cfg.trainer, "vae_weight_decay", cfg.optim.weight_decay))
    if mode_trains_vae and vae is not None:
        trainable_vae_params = [param for param in vae.parameters() if param.requires_grad]
        if not trainable_vae_params:
            raise ValueError("VAE training mode selected but no VAE parameters are trainable.")
        optimizer_param_groups.append(
            {
                "params": trainable_vae_params,
                "lr": vae_lr,
                "weight_decay": vae_weight_decay,
            }
        )
    if not optimizer_param_groups:
        raise ValueError("No trainable parameter groups were configured for the optimizer.")
    optimizer = torch.optim.AdamW(
        optimizer_param_groups,
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        eps=cfg.optim.eps,
        weight_decay=cfg.optim.weight_decay,
    )
    optimizer_discriminator: torch.optim.Optimizer | None = None
    if patchgan_active and discriminator is not None:
        disc_trainable_params = [param for param in discriminator.parameters() if param.requires_grad]
        if not disc_trainable_params:
            raise ValueError("PatchGAN is enabled but discriminator has no trainable parameters.")
        optimizer_discriminator = torch.optim.AdamW(
            disc_trainable_params,
            lr=patchgan_lr,
            betas=patchgan_betas,
            eps=patchgan_eps,
            weight_decay=patchgan_weight_decay,
        )

    scheduler, scheduler_interval, scheduler_monitor = configure_scheduler(
        optimizer, getattr(cfg.optim, "scheduler", None)
    )

    start_step = 0
    if checkpoint_cfg is not None:
        load_path = checkpoint_cfg.get("load_path")
        load_strict = bool(checkpoint_cfg.get("load_strict", True))
        if load_path:
            ckpt_path = Path(str(load_path)).expanduser()
            if not ckpt_path.is_absolute():
                ckpt_path = Path(to_absolute_path(str(ckpt_path)))
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint file '{ckpt_path}' not found.")
            if is_main_process:
                print(f"[Checkpoint] Loading checkpoint from {ckpt_path}")
            checkpoint_payload = torch.load(ckpt_path, map_location="cpu")

            if model is not None:
                module_to_load = unwrap_model(model)
                model_state = checkpoint_payload.get("model")
                if model_state is None:
                    raise KeyError("Checkpoint payload did not contain 'model' state.")
                module_to_load.load_state_dict(model_state, strict=load_strict)
            if vae is not None:
                vae_state = checkpoint_payload.get("vae")
                if vae_state is not None:
                    vae.load_state_dict(vae_state, strict=load_strict)
            if discriminator is not None:
                disc_state = checkpoint_payload.get("discriminator")
                if disc_state is not None:
                    discriminator.load_state_dict(disc_state, strict=load_strict)

            optimizer_state = checkpoint_payload.get("optimizer")
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
            disc_optimizer_state = checkpoint_payload.get("optimizer_discriminator")
            if optimizer_discriminator is not None and disc_optimizer_state is not None:
                optimizer_discriminator.load_state_dict(disc_optimizer_state)
            # set lr to cfg.optim.lr in case it differs from the checkpoint
            # for param_group in optimizer.param_groups:
            #     param_group["lr"] = cfg.optim.lr

            scheduler_state = checkpoint_payload.get("scheduler")
            if scheduler is not None and scheduler_state is not None:
                scheduler.load_state_dict(scheduler_state)
            #     scheduler.base_lrs = [group["lr"] for group in optimizer.param_groups]
            #     if hasattr(scheduler, "_last_lr"):
            #         scheduler._last_lr = scheduler.base_lrs.copy()
            # scheduler.T_0 = cfg.trainer.max_steps
            
            ema_state = checkpoint_payload.get("ema")
            if ema_model is not None:
                load_ema_state(ema_model, ema_state)
            vae_ema_state = checkpoint_payload.get("vae_ema")
            if vae_ema_model is not None:
                load_ema_state(vae_ema_model, vae_ema_state)

            start_step = int(checkpoint_payload.get("step", 0))
            if is_main_process:
                print(f"[Checkpoint] Resuming from step {start_step}.")


    def maybe_save_checkpoint(step: int, *, is_final: bool = False) -> None:
        if (checkpoint_cfg is None or ckpt_dir is None or not is_main_process):
            return
        if not is_final:
            interval = int(checkpoint_cfg.get("interval", 0))
            if interval <= 0 or step % interval != 0:
                return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tag = "final" if is_final else f"step_{step:06d}"
        ckpt_path = ckpt_dir / f"checkpoint_{tag}.pt"
        model_to_save = unwrap_model(model) if model is not None else None
        # Safely try to include EMA state if the variable exists in the enclosing
        # scope. Use try/except to avoid NameError if EMA wasn't created.
        ema_state = None
        try:
            if ema_model is not None:
                ema_state = ema_model.state_dict()
        except NameError:
            ema_state = None
        vae_ema_state = None
        if vae_ema_model is not None:
            vae_ema_state = vae_ema_model.state_dict()

        checkpoint_payload = {
            "step": step,
            "model": model_to_save.state_dict() if model_to_save is not None else None,
            "vae": vae.state_dict() if vae is not None else None,
            "discriminator": discriminator.state_dict() if discriminator is not None else None,
            "optimizer": optimizer.state_dict(),
            "optimizer_discriminator": (
                optimizer_discriminator.state_dict() if optimizer_discriminator is not None else None
            ),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "ema": ema_state,
            "vae_ema": vae_ema_state,
            "config": resolved_cfg,
        }
        torch.save(checkpoint_payload, ckpt_path)
        if not is_final:
            keep_last = checkpoint_cfg.get("keep_last")
            if isinstance(keep_last, int) and keep_last > 0:
                step_checkpoints = sorted(ckpt_dir.glob("checkpoint_step_*.pt"))
                excess = len(step_checkpoints) - keep_last
                if excess > 0:
                    for old_ckpt in step_checkpoints[:excess]:
                        try:
                            old_ckpt.unlink()
                        except OSError:
                            pass
        if is_main_process:
            print(f"[Checkpoint] Saved checkpoint to {ckpt_path}")

    if model is not None:
        if mode_uses_generator:
            model.train()
        else:
            model.eval()
    if vae is not None:
        if mode_trains_vae:
            vae.train()
        else:
            vae.eval()
    if discriminator is not None:
        if mode_trains_vae:
            discriminator.train()
        else:
            discriminator.eval()

    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        steps_per_epoch = None

    current_epoch = 0
    if steps_per_epoch is not None and steps_per_epoch > 0:
        current_epoch = start_step // steps_per_epoch

    if isinstance(train_sampler, DistributedSampler):
        train_sampler.set_epoch(current_epoch)

    train_iter = iter(train_loader)

    if start_step >= cfg.trainer.max_steps and is_main_process:
        print(
            f"[Checkpoint] Loaded checkpoint at step {start_step}, which meets or exceeds max_steps {cfg.trainer.max_steps}."
        )

    last_step = start_step
    step_iter = range(start_step + 1, cfg.trainer.max_steps + 1)
    progress = tqdm(
        step_iter,
        desc="Train",
        initial=start_step,
        total=cfg.trainer.max_steps,
        disable=not is_main_process,
        dynamic_ncols=True,
    )
    for global_step in progress:
        last_step = global_step
        step_start = time.perf_counter()
        try:
            batch = next(train_iter)
        except StopIteration:
            current_epoch += 1
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(current_epoch)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        images, labels = batch
        images = images.to(device)
        if labels is not None:
            labels = labels.to(device=device, dtype=torch.long)

        phase = resolve_training_phase(
            training_mode,
            global_step,
            vae_pretrain_steps=vae_pretrain_steps,
        )
        phase_uses_generator = phase in {"generator_only", "joint"}
        phase_trains_vae = phase in {"vae_only", "joint"}
        if phase_uses_generator and use_class_conditioning and labels is None:
            raise ValueError("Class conditioning enabled but training dataset did not provide labels.")
        if phase_trains_vae and vae is None:
            raise RuntimeError("Active training phase requires VAE, but no VAE is configured.")

        patchgan_step_active = (
            phase_trains_vae
            and discriminator is not None
            and optimizer_discriminator is not None
            and global_step >= patchgan_start_step
        )
        disc_factor_value = patchgan_disc_factor if patchgan_step_active else 0.0

        optimizer.zero_grad(set_to_none=True)
        with amp_context():
            module_ref = unwrap_model(model) if model is not None else None
            generator_loss: torch.Tensor | None = None
            vae_total_loss: torch.Tensor | None = None
            vae_recon_loss: torch.Tensor | None = None
            vae_lpips_loss: torch.Tensor | None = None
            vae_kl_loss: torch.Tensor | None = None
            vae_adv_raw_loss: torch.Tensor | None = None
            vae_adv_loss: torch.Tensor | None = None
            vae_adv_weight_value: torch.Tensor | None = None
            vae_adv_adaptive_applied = False
            kl_beta_value: float | None = None
            sampled_latents_for_generator: torch.Tensor | None = None
            reconstructions: torch.Tensor | None = None
            latent_std: torch.Tensor | None = None

            if phase_trains_vae:
                posterior = vae.encode(images)
                latent_sample = posterior.sample()
                latent_for_generator = (
                    posterior.mode() if online_encoding_use_mode else latent_sample
                )
                latent_std = latent_sample.detach().std(unbiased=False)
                reconstructions = vae.decode(latent_sample)
                if recon_type == "l1":
                    vae_recon_loss = F.l1_loss(reconstructions, images, reduction="mean")
                else:
                    vae_recon_loss = F.mse_loss(reconstructions, images, reduction="mean")
                vae_recon_loss = vae_recon_loss * recon_weight

                if lpips_model is not None:
                    vae_lpips_loss = lpips_model(reconstructions, images).mean() * lpips_weight
                else:
                    vae_lpips_loss = torch.zeros((), device=device, dtype=vae_recon_loss.dtype)

                kl_beta_value = compute_kl_beta(
                    base_beta=kl_beta_base,
                    step=global_step,
                    warmup_steps=kl_warmup_steps,
                    start_beta=kl_beta_start,
                )
                vae_kl_loss = compute_kl_loss(
                    posterior,
                    free_bits=kl_free_bits,
                    normalize_by_spatial=kl_normalize_spatial,
                )

                if patchgan_step_active and discriminator is not None:
                    set_requires_grad(discriminator, False)
                    fake_scores = discriminator(reconstructions)
                    vae_adv_raw_loss = compute_generator_adv_loss(
                        fake_scores,
                        loss_type=patchgan_loss_type,
                        use_sigmoid_output=patchgan_use_sigmoid_output,
                    )
                    if patchgan_use_adaptive_weight:
                        balance_loss = vae_recon_loss + vae_lpips_loss
                        if patchgan_adaptive_include_kl:
                            balance_loss = balance_loss + (vae_kl_loss * kl_beta_value)
                        vae_adv_weight_value, vae_adv_adaptive_applied = compute_adaptive_gan_weight(
                            reconstruction_loss=balance_loss,
                            gan_loss=vae_adv_raw_loss,
                            last_layer=patchgan_last_layer,
                            base_weight=patchgan_weight,
                            eps=patchgan_adaptive_eps,
                            min_value=patchgan_adaptive_min,
                            max_value=patchgan_adaptive_max,
                        )
                    else:
                        vae_adv_weight_value = torch.as_tensor(
                            patchgan_weight,
                            device=vae_adv_raw_loss.device,
                            dtype=vae_adv_raw_loss.dtype,
                        )
                    vae_adv_loss = vae_adv_raw_loss * vae_adv_weight_value * disc_factor_value
                    set_requires_grad(discriminator, True)
                else:
                    vae_adv_loss = torch.zeros((), device=device, dtype=vae_recon_loss.dtype)
                    vae_adv_raw_loss = torch.zeros((), device=device, dtype=vae_recon_loss.dtype)
                    vae_adv_weight_value = torch.zeros((), device=device, dtype=vae_recon_loss.dtype)

                vae_total_loss = vae_recon_loss + vae_lpips_loss + (vae_kl_loss * kl_beta_value) + vae_adv_loss

                if phase_uses_generator and latent_mode and online_encoding:
                    sampled_latents_for_generator = latent_for_generator * vae_scale_factor
                    if not joint_train_through_vae:
                        sampled_latents_for_generator = sampled_latents_for_generator.detach()

            if phase_uses_generator:
                if module_ref is None:
                    raise RuntimeError("Generator phase is active but generator model is not initialized.")
                canvas = images.contiguous()
                if latent_mode and online_encoding:
                    if sampled_latents_for_generator is not None:
                        canvas = sampled_latents_for_generator
                    else:
                        with torch.no_grad():
                            canvas = _encode_for_generator(
                                vae,
                                images,
                                vae_scale_factor=vae_scale_factor,
                                use_mode=online_encoding_use_mode,
                            )
                patch_tokens = module_ref.patchify(canvas, module_ref.patch_size)  # (B, N, dim_patch)

                perm = sample_permutations(images.size(0), num_patches, device)
                ordered_tokens = gather_by_permutation(patch_tokens, perm)
                train_step_kwargs = dict(
                    history=ordered_tokens,
                    history_idx=perm,
                    query_idx=perm,
                    condition=labels,
                    target=ordered_tokens,
                )
                forward_train_kwargs = dict(train_step_kwargs)
                forward_train_kwargs["return_train_loss"] = True
                forward_train_kwargs["history_is_latent"] = False
                if model is None:
                    raise RuntimeError("Generator phase is active but generator model is not initialized.")
                try:
                    # Route the gradient-producing pass through the wrapped DDP module.
                    generator_loss = model(**forward_train_kwargs)
                except TypeError as exc:
                    # Backward-compatible fallback for generator variants without forward dispatch.
                    if "return_train_loss" not in str(exc):
                        raise
                    generator_loss = module_ref.train_step(**train_step_kwargs)
                generator_loss = generator_loss.float()

            if phase_trains_vae and phase_uses_generator:
                loss = (joint_vae_weight * vae_total_loss) + (joint_generator_weight * generator_loss)
            elif phase_trains_vae:
                loss = vae_total_loss
            elif phase_uses_generator:
                loss = generator_loss
            else:
                raise RuntimeError(f"Unsupported effective training phase '{phase}'.")

        loss = loss.float()
        loss.backward()
        if phase_trains_vae and vae is not None and distributed:
            average_gradients(vae.parameters(), world_size)
        optimizer.step()
        if phase_uses_generator and ema_model is not None:
            ema_model.update()
        if phase_trains_vae and vae_ema_model is not None:
            vae_ema_model.update()
        step_scheduler_on_step(scheduler, scheduler_interval)

        discriminator_loss: torch.Tensor | None = None
        disc_real_score_mean: torch.Tensor | None = None
        disc_fake_score_mean: torch.Tensor | None = None
        disc_real_margin: torch.Tensor | None = None
        disc_fake_margin: torch.Tensor | None = None
        if (
            patchgan_step_active
            and discriminator is not None
            and optimizer_discriminator is not None
            and reconstructions is not None
            and disc_factor_value > 0.0
        ):
            optimizer_discriminator.zero_grad(set_to_none=True)
            with amp_context():
                real_scores = discriminator(images)
                fake_scores = discriminator(reconstructions.detach())
                disc_real_score_mean = real_scores.mean().detach()
                disc_fake_score_mean = fake_scores.mean().detach()
                if patchgan_loss_type == "hinge":
                    disc_real_margin = F.relu(1.0 - real_scores).mean().detach()
                    disc_fake_margin = F.relu(1.0 + fake_scores).mean().detach()
                discriminator_loss = compute_discriminator_adv_loss(
                    real_scores,
                    fake_scores,
                    loss_type=patchgan_loss_type,
                    use_sigmoid_output=patchgan_use_sigmoid_output,
                ) * disc_factor_value
            discriminator_loss = discriminator_loss.float()
            discriminator_loss.backward()
            if distributed:
                average_gradients(discriminator.parameters(), world_size)
            optimizer_discriminator.step()

        reduced_loss = reduce_tensor(loss.detach(), world_size) if distributed else loss.detach()
        scalar_loss = reduced_loss.item()
        reduced_generator_loss = None
        if generator_loss is not None:
            reduced_generator_loss = (
                reduce_tensor(generator_loss.detach(), world_size)
                if distributed
                else generator_loss.detach()
            )
        reduced_vae_loss = None
        reduced_vae_recon = None
        reduced_vae_lpips = None
        reduced_vae_kl = None
        reduced_vae_adv_raw = None
        reduced_vae_adv = None
        reduced_vae_adv_weight = None
        reduced_latent_std = None
        reduced_discriminator_loss = None
        reduced_disc_real_score_mean = None
        reduced_disc_fake_score_mean = None
        reduced_disc_real_margin = None
        reduced_disc_fake_margin = None
        if vae_total_loss is not None:
            reduced_vae_loss = (
                reduce_tensor(vae_total_loss.detach(), world_size)
                if distributed
                else vae_total_loss.detach()
            )
        if vae_recon_loss is not None:
            reduced_vae_recon = (
                reduce_tensor(vae_recon_loss.detach(), world_size)
                if distributed
                else vae_recon_loss.detach()
            )
        if vae_lpips_loss is not None:
            reduced_vae_lpips = (
                reduce_tensor(vae_lpips_loss.detach(), world_size)
                if distributed
                else vae_lpips_loss.detach()
            )
        if vae_kl_loss is not None:
            reduced_vae_kl = (
                reduce_tensor(vae_kl_loss.detach(), world_size)
                if distributed
                else vae_kl_loss.detach()
            )
        if vae_adv_raw_loss is not None:
            reduced_vae_adv_raw = (
                reduce_tensor(vae_adv_raw_loss.detach(), world_size)
                if distributed
                else vae_adv_raw_loss.detach()
            )
        if vae_adv_loss is not None:
            reduced_vae_adv = (
                reduce_tensor(vae_adv_loss.detach(), world_size)
                if distributed
                else vae_adv_loss.detach()
            )
        if vae_adv_weight_value is not None:
            reduced_vae_adv_weight = (
                reduce_tensor(vae_adv_weight_value.detach(), world_size)
                if distributed
                else vae_adv_weight_value.detach()
            )
        if latent_std is not None:
            reduced_latent_std = (
                reduce_tensor(latent_std.detach(), world_size)
                if distributed
                else latent_std.detach()
            )
        if discriminator_loss is not None:
            reduced_discriminator_loss = (
                reduce_tensor(discriminator_loss.detach(), world_size)
                if distributed
                else discriminator_loss.detach()
            )
        if disc_real_score_mean is not None:
            reduced_disc_real_score_mean = (
                reduce_tensor(disc_real_score_mean, world_size)
                if distributed
                else disc_real_score_mean
            )
        if disc_fake_score_mean is not None:
            reduced_disc_fake_score_mean = (
                reduce_tensor(disc_fake_score_mean, world_size)
                if distributed
                else disc_fake_score_mean
            )
        if disc_real_margin is not None:
            reduced_disc_real_margin = (
                reduce_tensor(disc_real_margin, world_size)
                if distributed
                else disc_real_margin
            )
        if disc_fake_margin is not None:
            reduced_disc_fake_margin = (
                reduce_tensor(disc_fake_margin, world_size)
                if distributed
                else disc_fake_margin
            )

        if is_main_process and global_step % cfg.trainer.log_interval == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = {
                "train/loss": scalar_loss,
                "train/lr": current_lr,
                "train/phase": phase,
            }
            if phase_trains_vae:
                train_metrics["train/patchgan_active"] = float(patchgan_step_active)
                train_metrics["train/disc_factor"] = float(disc_factor_value)
                train_metrics["train/patchgan_adaptive_enabled"] = float(patchgan_use_adaptive_weight)
                train_metrics["train/patchgan_adaptive_applied"] = float(vae_adv_adaptive_applied)
                if optimizer_discriminator is not None:
                    train_metrics["train/lr_discriminator"] = optimizer_discriminator.param_groups[0]["lr"]
            if reduced_generator_loss is not None:
                train_metrics["train/loss_gen"] = float(reduced_generator_loss.item())
            if reduced_vae_loss is not None:
                train_metrics["train/loss_vae"] = float(reduced_vae_loss.item())
            if reduced_vae_recon is not None:
                train_metrics["train/loss_vae_recon"] = float(reduced_vae_recon.item())
            if reduced_vae_lpips is not None:
                train_metrics["train/loss_vae_lpips"] = float(reduced_vae_lpips.item())
            if reduced_vae_kl is not None:
                train_metrics["train/loss_vae_kl"] = float(reduced_vae_kl.item())
            if reduced_vae_adv_raw is not None:
                train_metrics["train/loss_vae_adv_raw"] = float(reduced_vae_adv_raw.item())
            if reduced_vae_adv_weight is not None:
                train_metrics["train/loss_vae_adv_weight"] = float(reduced_vae_adv_weight.item())
            if reduced_vae_adv is not None:
                train_metrics["train/loss_vae_adv"] = float(reduced_vae_adv.item())
            if reduced_latent_std is not None:
                train_metrics["train/latent_std"] = float(reduced_latent_std.item())
            if reduced_discriminator_loss is not None:
                train_metrics["train/loss_discriminator"] = float(reduced_discriminator_loss.item())
            if reduced_disc_real_score_mean is not None:
                train_metrics["train/disc_real_score_mean"] = float(reduced_disc_real_score_mean.item())
            if reduced_disc_fake_score_mean is not None:
                train_metrics["train/disc_fake_score_mean"] = float(reduced_disc_fake_score_mean.item())
            if reduced_disc_real_margin is not None:
                train_metrics["train/disc_real_hinge_margin"] = float(reduced_disc_real_margin.item())
            if reduced_disc_fake_margin is not None:
                train_metrics["train/disc_fake_hinge_margin"] = float(reduced_disc_fake_margin.item())
            if kl_beta_value is not None:
                train_metrics["train/kl_beta"] = float(kl_beta_value)
            print(
                f"Step {global_step}: phase={phase}, train_loss = {scalar_loss:.6f}, "
                f"lr = {current_lr:.6e}"
            )
            if wandb_run is not None:
                wandb_run.log(train_metrics, step=global_step)

        

        should_eval = (
            eval_interval is not None
            and global_step % eval_interval == 0
            and (
                (phase_uses_generator and generator_eval_enabled)
                or (phase_trains_vae and vae_eval_enabled)
            )
        )
        should_log_images = (
            mode_uses_generator
            and log_img_interval is not None
            and num_eval_images > 0
            and global_step % log_img_interval == 0
        )
        should_log_vae_images = (
            mode_trains_vae
            and log_img_interval is not None
            and num_eval_images > 0
            and global_step % log_img_interval == 0
        )
        logged_images_this_step = False

        if (
            should_log_vae_images
            and is_main_process
            and phase_trains_vae
            and reconstructions is not None
        ):
            log_vae_reconstructions(
                global_step=global_step,
                originals=images,
                reconstructions=reconstructions,
                save_dir=samples_dir,
                num_images=num_eval_images,
                wandb_run=wandb_run,
            )

        if should_eval:
            local_val_loss: Optional[float] = None

            if phase_uses_generator and generator_eval_enabled:
                logged_images_this_step = True
                ema_eval_model = select_model_for_eval(model, ema_model)
                data_cfg = cfg.get("data", None)
                given_sudoku_numbers = resolve_sudoku_given_numbers(data_cfg)
                given_sudoku_numbers_for_samples = resolve_log_eval_given_numbers(
                    getattr(cfg.trainer, "log_eval_given_numbers", None)
                )
                if given_sudoku_numbers_for_samples is None:
                    given_sudoku_numbers_for_samples = resolve_log_eval_given_numbers(
                        given_sudoku_numbers
                    )
                metrics = evaluate(
                    ema_eval_model,
                    val_loader,
                    device,
                    num_images=cfg.trainer.get("num_fid_eval_images", 50000),
                    vae=vae,
                    real_dataset_path=fid_reference_path,
                    metrics=eval_metrics,
                    img_height=img_size,
                    img_width=img_size,
                    batch_size=cfg.trainer.get("eval_batch_size", 64),
                    online_encoding=online_encoding,
                    online_encoding_use_mode=online_encoding_use_mode,
                    vae_scale_factor=vae_scale_factor,
                    fid_tmp_dir=cfg.trainer.get("fid_tmp_dir", None),
                    fid_cache_root=cfg.trainer.get("fid_cache_root", None),
                    fid_real_cache_name=cfg.trainer.get("fid_real_cache_name", None),
                    fid_samples_find_deep=bool(cfg.trainer.get("fid_samples_find_deep", False)),
                    fid_distributed=bool(cfg.trainer.get("fid_distributed", True)),
                    given_sudoku_numbers=given_sudoku_numbers,
                )
                fid = metrics.get("fid", None)
                inception_score_mean = metrics.get("inception_score_mean", None)
                inception_score_std = metrics.get("inception_score_std", None)
                accuracy = metrics.get("accuracy", None)
                if is_main_process:
                    if fid is not None:
                        print(f"[Eval] Step {global_step}: FID = {fid:.6f}")
                    if inception_score_mean is not None:
                        print(
                            f"[Eval] Step {global_step}: Inception Score = "
                            f"{inception_score_mean:.6f} ± {inception_score_std:.6f}"
                        )
                    if accuracy is not None:
                        for difficulty, acc_value in accuracy.items():
                            print(f"[Eval] Step {global_step}: Sudoku Accuracy ({difficulty}) = {acc_value:.6f}")
                    if wandb_run is not None:
                        if fid is not None:
                            wandb_run.log({"eval/FID": fid}, step=global_step)
                        if inception_score_mean is not None:
                            wandb_run.log({"eval/Inception_Score": inception_score_mean}, step=global_step)
                            wandb_run.log({"eval/Inception_Score_Std": inception_score_std}, step=global_step)
                        if accuracy is not None:
                            for difficulty, acc_value in accuracy.items():
                                wandb_run.log({f"eval/Accuracy_{difficulty}": acc_value}, step=global_step)
                    if num_eval_images > 0:
                        try:
                            batch = next(iter(val_loader)) if val_loader is not None else None
                            if online_encoding and latent_mode and batch is not None:
                                images, labels = batch
                                images = images.to(device=device, dtype=next(model.parameters()).dtype)
                                with torch.no_grad():
                                    images = _encode_for_generator(
                                        vae,
                                        images,
                                        vae_scale_factor=vae_scale_factor,
                                        use_mode=online_encoding_use_mode,
                                    )
                                batch = (images, labels)
                        except Exception:
                            batch = None
                        log_eval_samples(
                            global_step=global_step,
                            model=ema_eval_model,
                            vae=vae,
                            device=device,
                            num_patches=num_patches,
                            dim_patch=dim_patch,
                            patch_size=patch_size,
                            img_size=img_size,
                            save_dir=samples_dir,
                            num_images=num_eval_images,
                            batch_size=4,
                            batch=batch,
                            num_classes=unwrap_model(model).n_classes,
                            amp_context=amp_context,
                            wandb_run=wandb_run,
                            latent_mode=latent_mode,
                            online_encoding=online_encoding,
                            online_encoding_use_mode=online_encoding_use_mode,
                            vae_scale_factor=vae_scale_factor,
                            given_sudoku_numbers=given_sudoku_numbers_for_samples,
                            log_attention_heatmaps=log_attention_heatmaps,
                            sudoku_evaluator=sudoku_evaluator,
                        )

            if phase_trains_vae and vae_eval_enabled:
                vae_eval_model = select_model_for_eval(vae, vae_ema_model)
                vae_metrics: dict[str, float] = {}
                if bool(eval_metrics.get("rfid", False)) and num_rfid_eval_images > 0:
                    rfid_metrics = evaluate_vae_reconstruction(
                        vae=vae_eval_model,
                        loader=vae_eval_loader,
                        device=device,
                        num_images=num_rfid_eval_images,
                        metrics={"rfid": True},
                        lpips_model=None,
                        fid_tmp_dir=cfg.trainer.get("fid_tmp_dir", None),
                        fid_samples_find_deep=bool(cfg.trainer.get("fid_samples_find_deep", False)),
                    )
                    vae_metrics.update(rfid_metrics)
                want_psnr_or_lpips = bool(eval_metrics.get("psnr", False)) or bool(
                    eval_metrics.get("lpips", False)
                )
                if want_psnr_or_lpips and num_vae_eval_images > 0:
                    quality_metrics: dict[str, Any] = {
                        "psnr": bool(eval_metrics.get("psnr", False)),
                        "lpips": bool(eval_metrics.get("lpips", False)),
                    }
                    psnr_lpips_metrics = evaluate_vae_reconstruction(
                        vae=vae_eval_model,
                        loader=vae_eval_loader,
                        device=device,
                        num_images=num_vae_eval_images,
                        metrics=quality_metrics,
                        lpips_model=vae_eval_lpips_model if quality_metrics["lpips"] else None,
                        fid_tmp_dir=cfg.trainer.get("fid_tmp_dir", None),
                        fid_samples_find_deep=bool(cfg.trainer.get("fid_samples_find_deep", False)),
                    )
                    vae_metrics.update(psnr_lpips_metrics)
                if is_main_process:
                    rfid_value = vae_metrics.get("rfid", None)
                    psnr_value = vae_metrics.get("psnr", None)
                    lpips_value = vae_metrics.get("lpips", None)
                    if rfid_value is not None:
                        print(f"[Eval] Step {global_step}: rFID = {rfid_value:.6f}")
                    if psnr_value is not None:
                        print(f"[Eval] Step {global_step}: PSNR = {psnr_value:.6f}")
                    if lpips_value is not None:
                        print(f"[Eval] Step {global_step}: LPIPS = {lpips_value:.6f}")
                    if wandb_run is not None:
                        to_log: dict[str, float] = {}
                        if rfid_value is not None:
                            to_log["eval/rFID"] = float(rfid_value)
                        if psnr_value is not None:
                            to_log["eval/PSNR"] = float(psnr_value)
                        if lpips_value is not None:
                            to_log["eval/LPIPS"] = float(lpips_value)
                        if to_log:
                            wandb_run.log(to_log, step=global_step)

            if distributed:
                loss_tensor = torch.full((1,), float("nan"), device=device, dtype=torch.float32)
                if local_val_loss is not None and is_main_process:
                    loss_tensor.fill_(float(local_val_loss))
                dist.broadcast(loss_tensor, src=0)
                value = float(loss_tensor.item())
                synced_val_loss = None if math.isnan(value) else value
            else:
                synced_val_loss = local_val_loss

            if scheduler is not None:
                metrics: dict[str, float] = {}
                if scheduler_monitor is None:
                    if synced_val_loss is not None:
                        metrics["val_loss"] = synced_val_loss
                else:
                    if synced_val_loss is None:
                        metrics = {}
                    else:
                        metrics["val_loss"] = synced_val_loss
                if scheduler_monitor is None or synced_val_loss is not None:
                    step_scheduler_on_epoch(
                        scheduler=scheduler,
                        interval=scheduler_interval,
                        monitor=scheduler_monitor,
                        metrics=metrics,
                    )

            if distributed:
                dist.barrier()

        if should_log_images and not logged_images_this_step:
            ema_eval_model = select_model_for_eval(model, ema_model)
            if is_main_process:
                try:
                    batch = next(iter(val_loader))
                    if online_encoding and latent_mode:
                        images, labels = batch
                        images = images.to(device=device, dtype=next(model.parameters()).dtype)
                        with torch.no_grad():
                            images = _encode_for_generator(
                                vae,
                                images,
                                vae_scale_factor=vae_scale_factor,
                                use_mode=online_encoding_use_mode,
                            )
                        batch = (images, labels)
                except Exception:
                    batch = None
                data_cfg = cfg.get("data", None)
                given_sudoku_numbers = resolve_sudoku_given_numbers(data_cfg)
                given_sudoku_numbers_for_samples = resolve_log_eval_given_numbers(
                    getattr(cfg.trainer, "log_eval_given_numbers", None)
                )
                if given_sudoku_numbers_for_samples is None:
                    given_sudoku_numbers_for_samples = resolve_log_eval_given_numbers(
                        given_sudoku_numbers
                    )
                log_eval_samples(
                    global_step=global_step,
                    model=ema_eval_model,
                    vae=vae,
                    device=device,
                    num_patches=num_patches,
                    dim_patch=dim_patch,
                    patch_size=patch_size,
                    img_size=img_size,
                    save_dir=samples_dir,
                    num_images=num_eval_images,
                    batch_size=4,
                    batch=batch,
                    num_classes=int(meta["n_classes"]),
                    amp_context=amp_context,
                    wandb_run=wandb_run,
                    latent_mode=latent_mode,
                    online_encoding=online_encoding,
                    online_encoding_use_mode=online_encoding_use_mode,
                    vae_scale_factor=vae_scale_factor,
                    given_sudoku_numbers=given_sudoku_numbers_for_samples,
                    log_attention_heatmaps=log_attention_heatmaps,
                    sudoku_evaluator=sudoku_evaluator,
                )
        maybe_save_checkpoint(global_step)

        if is_main_process:
            progress.set_postfix(loss=f"{scalar_loss:.4f}")
    if checkpoint_cfg is not None and checkpoint_cfg.get("save_on_exit", False):
        maybe_save_checkpoint(last_step, is_final=True)

    if wandb_run is not None:
        wandb_run.finish()

    if distributed and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
