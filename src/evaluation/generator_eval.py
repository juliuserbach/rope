"""Generator evaluation, qualitative logging, and sample helpers."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
import wandb

from src import fid_eval, mnist_sudoku_evaluation
from src.combined_generator import CombinedGenerator
from src.patch_utils import sample_permutations
from src.policy import RandomPlanner
from src.training import unwrap_model
from src.utils import decode, prefill_sudoku_history
from src.vae import AutoencoderKL
from src.visualization import save_attention_heatmap

WandbRun = Any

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
    save_dir: Path | None,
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
    save_to_disk: bool = True,
) -> None:
    if not save_to_disk and wandb_run is None:
        return
    if save_to_disk and save_dir is None:
        return
    vae_module = unwrap_model(vae) if isinstance(vae, torch.nn.Module) else vae
    vae_was_training = bool(getattr(vae_module, "training", False)) if vae_module is not None else False
    if vae_module is not None:
        vae_module.eval()
    
    use_class_conditioning = getattr(model, "use_class_conditioning", True)
    labels_from_batch = False
    labels = None
    if use_class_conditioning:
        batch_labels: torch.Tensor | None = None
        if batch is not None:
            _, batch_labels_raw = batch
            if batch_labels_raw is not None:
                batch_labels = batch_labels_raw.to(device=device, dtype=torch.long).view(-1)

        if batch_labels is not None and batch_labels.numel() >= batch_size:
            candidate = batch_labels[:batch_size]
            if torch.all(candidate >= 0):
                labels = candidate
                labels_from_batch = True
        if labels is None:
            if num_classes is None or num_classes <= 0:
                raise ValueError(
                    "Class conditioning enabled but no valid labels were available. "
                    "Provide a labelled batch or set num_classes > 0."
                )
            labels = torch.arange(num_classes, device=device).repeat(
                math.ceil(batch_size / num_classes)
            )[:batch_size].to(dtype=torch.long)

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

    save_dir_step: Path | None = None
    if save_to_disk:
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
    show_reference_panel = batch is not None and originals is not None
    if use_class_conditioning and not labels_from_batch:
        show_reference_panel = False

    for idx in range(num_to_save):
        panels: list[torch.Tensor] = []
        if show_reference_panel:
            # expand to 1 channel to 3 channels if needed
            originals_ = originals[idx].expand(3, -1, -1)
            panels.append(originals_)
        if violation_visuals_cpu is not None:
            panels.append(violation_visuals_cpu[idx])
        else:
            panels.append(reconstructions[idx].expand(3, -1, -1))
        comparison = torch.stack(panels, dim=0)
        if save_to_disk and save_dir_step is not None:
            sample_path = save_dir_step / f"sample_{idx:02d}.png"
            save_image(comparison, sample_path, nrow=len(panels))
            if logged_images is not None:
                logged_images.append(wandb.Image(str(sample_path)))
        elif logged_images is not None:
            grid = make_grid(comparison, nrow=len(panels))
            logged_images.append(wandb.Image(grid, caption=f"sample {idx:02d}"))

    if save_to_disk and save_dir_step is not None:
        print(f"[Eval] Saved {num_to_save} sample pairs to {save_dir_step}")
    elif logged_images is not None:
        print(f"[Eval] Logged {num_to_save} sample pairs to W&B (no local files).")

    heatmaps_saved = 0
    heatmap_dir: Path | None = None
    if log_attention_heatmaps and attention_records is not None:
        for source, record in attention_records.items():
            heatmaps = record.get("heatmaps", None)
            if not heatmaps:
                continue
            query_indices = record.get("query_indices", None)
            title_prefix = record.get("title_prefix", f"{source.title()} attention")
            if save_to_disk and save_dir_step is not None:
                heatmap_dir = save_dir_step / "attention"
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
                if save_to_disk and heatmap_dir is not None:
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
                    if save_to_disk and heatmap_dir is not None:
                        attention_logged_images.append(
                            wandb.Image(str(heatmap_path), caption=title)
                        )
                    else:
                        attention_image = heatmap.detach().float().cpu()
                        if attention_image.ndim == 2:
                            attention_image = attention_image.unsqueeze(0)
                        attention_logged_images.append(
                            wandb.Image(attention_image, caption=title)
                        )
        if heatmaps_saved:
            if save_to_disk and heatmap_dir is not None:
                print(f"[Eval] Saved {heatmaps_saved} attention maps to {heatmap_dir}")
            else:
                print(f"[Eval] Logged {heatmaps_saved} attention maps to W&B (no local files).")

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
    save_dir: Path | None,
    num_images: int = 4,
    wandb_run: Optional[WandbRun] = None,
    save_to_disk: bool = True,
) -> None:
    if not save_to_disk and wandb_run is None:
        return
    if save_to_disk and save_dir is None:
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

    save_dir_step: Path | None = None
    if save_to_disk:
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
        if save_to_disk and save_dir_step is not None:
            sample_path = save_dir_step / f"sample_{idx:02d}.png"
            save_image(comparison, sample_path, nrow=2)
            if logged_images is not None:
                logged_images.append(
                    wandb.Image(str(sample_path), caption="original | reconstruction")
                )
        elif logged_images is not None:
            grid = make_grid(comparison, nrow=2)
            logged_images.append(
                wandb.Image(grid, caption="original | reconstruction")
            )

    if save_to_disk and save_dir_step is not None:
        print(f"[Eval] Saved {num_to_save} VAE reconstruction pairs to {save_dir_step}")
    elif logged_images is not None:
        print(f"[Eval] Logged {num_to_save} VAE reconstruction pairs to W&B (no local files).")
    if wandb_run is not None and logged_images:
        wandb_run.log({"eval/vae_recon": logged_images}, step=global_step)
