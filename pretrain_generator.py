"""
Entry point for generator pre-training experiments.
Uses Hydra to compose hierarchical configuration files under the config/ tree.
"""
import math
import os
import time
import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from contextlib import nullcontext
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image
from tqdm import tqdm
import wandb
from hydra.utils import instantiate, to_absolute_path

from x_transformers.attend import Intermediates
from ema_pytorch import EMA

from src.model_factory import build_generator_from_cfg, inject_generator_defaults, resolve_model_meta
from src.vae import AutoencoderKL
from src.utils import decode, fill_sudoku_patches, get_vae_scale_factor
from src import fid_eval
from src.policy import RandomPlanner
from src.greedy_sudoku_policy import GreedySudokuPlanner
from src.combined_generator import CombinedGenerator
from src import mnist_sudoku_evaluation
from src.visualization import build_attention_heatmaps, save_attention_heatmap

WandbRun = Any


def init_distributed(timeout_seconds: Optional[int] = None) -> tuple[bool, int, int, int]:
    """
    Initialise torch.distributed if the launch environment defines a multi-process world.

    Returns:
        is_distributed, global_rank, world_size, local_rank.
    """
    if not dist.is_available():
        return False, 0, 1, 0

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, int(os.environ.get("LOCAL_RANK", "0"))

    if dist.is_initialized():
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(torch.cuda.device_count(), 1))))
        return True, rank, dist.get_world_size(), local_rank

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(torch.cuda.device_count(), 1))))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    init_kwargs: dict[str, Any] = {"backend": backend}
    if timeout_seconds is not None and int(timeout_seconds) > 0:
        init_kwargs["timeout"] = datetime.timedelta(seconds=int(timeout_seconds))
    dist.init_process_group(**init_kwargs)
    return True, rank, world_size, local_rank


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module when wrapped with DistributedDataParallel."""
    return model.module if isinstance(model, DDP) else model


def parameter_breakdown(
    module: torch.nn.Module,
    *,
    head_attr_names: tuple[str, ...] = (),
) -> dict[str, int]:
    """Return total/trainable parameter counts with an optional named head split."""
    seen_param_ids: set[int] = set()
    total = 0
    trainable = 0
    for param in module.parameters():
        param_id = id(param)
        if param_id in seen_param_ids:
            continue
        seen_param_ids.add(param_id)
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count

    head_param_ids: set[int] = set()
    for attr_name in head_attr_names:
        submodule = getattr(module, attr_name, None)
        if not isinstance(submodule, torch.nn.Module):
            continue
        for param in submodule.parameters():
            head_param_ids.add(id(param))

    head_total = 0
    head_trainable = 0
    if head_param_ids:
        seen_head_ids: set[int] = set()
        for param in module.parameters():
            param_id = id(param)
            if param_id not in head_param_ids or param_id in seen_head_ids:
                continue
            seen_head_ids.add(param_id)
            count = int(param.numel())
            head_total += count
            if param.requires_grad:
                head_trainable += count

    return {
        "total": total,
        "trainable": trainable,
        "head_total": head_total,
        "head_trainable": head_trainable,
        "non_head_total": total - head_total,
        "non_head_trainable": trainable - head_trainable,
    }


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """
    Average a tensor across all distributed workers.
    """
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= world_size
    return reduced


def make_amp_context(device: torch.device, precision: str) -> Callable[[], Any]:
    precision = (precision or "fp32").lower()
    if device.type == "cuda" and precision in {"bf16", "bfloat16"}:
        return lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext


def setup_wandb(
    logging_cfg: DictConfig | None,
    resolved_cfg: dict[str, Any],
    *,
    is_main_process: bool,
) -> Optional[WandbRun]:
    if logging_cfg is None:
        return None
    if not is_main_process:
        return None

    init_kwargs: dict[str, Any] = {}
    init_kwargs["settings"] = {"init_timeout": 240}
    for field in ("project", "entity", "mode", "group", "job_type", "name"):
        value = getattr(logging_cfg, field, None)
        if value:
            init_kwargs[field] = value
    tags = getattr(logging_cfg, "tags", None)
    if tags:
        init_kwargs["tags"] = list(tags)

    run = wandb.init(**init_kwargs)
    if run is not None:
        run.config.update(resolved_cfg, allow_val_change=True)
    return run


def configure_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: DictConfig | None,
) -> tuple[Any, str, str | None]:
    """
    Build a torch scheduler from a Hydra config.

    Returns the scheduler instance, its stepping interval ('step' or 'epoch'),
    and the metric key to monitor (if required).
    """
    if scheduler_cfg is None:
        return None, "step", None

    cfg_dict = OmegaConf.to_container(scheduler_cfg, resolve=True)
    if not isinstance(cfg_dict, dict):
        raise TypeError("cfg.optim.scheduler must resolve to a mapping.")

    scheduler_name = cfg_dict.get("name")
    if not scheduler_name:
        raise ValueError("cfg.optim.scheduler.name must be provided when configuring a scheduler.")

    scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_name, None)
    if scheduler_cls is None:
        raise ValueError(f"Unknown torch.optim.lr_scheduler '{scheduler_name}'.")

    args = cfg_dict.get("args") or []
    kwargs = cfg_dict.get("kwargs") or {}

    interval = str(cfg_dict.get("interval", "step")).lower()
    if interval not in {"step", "epoch"}:
        raise ValueError("cfg.optim.scheduler.interval must be 'step' or 'epoch'.")

    monitor = cfg_dict.get("monitor")
    scheduler = scheduler_cls(optimizer, *args, **kwargs)
    return scheduler, interval, monitor


def step_scheduler_on_epoch(
    scheduler: Any,
    interval: str,
    monitor: str | None,
    metrics: dict[str, float],
) -> None:
    """Step an epoch-based scheduler while checking that the monitored metric exists."""
    if scheduler is None or interval != "epoch":
        return

    if monitor is None:
        scheduler.step()
        return

    if monitor not in metrics:
        available = ", ".join(sorted(metrics))
        raise ValueError(
            f"Scheduler monitor '{monitor}' is not available. Supported metrics: {available or '[]'}."
        )

    scheduler.step(metrics[monitor])


def step_scheduler_on_step(scheduler: Any, interval: str) -> None:
    """Step a step-based scheduler."""
    if scheduler is not None and interval == "step":
        scheduler.step()


def sample_permutations(batch_size: int, num_patches: int, device: torch.device) -> torch.Tensor:
    """Return a batch of random permutations as LongTensor of shape (B, N)."""
    return torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=-1)


def gather_by_permutation(tensor: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """
    Reorder `tensor` (B, N, D) according to per-example permutations (B, N).
    """
    gather_index = permutation.unsqueeze(-1).expand(-1, -1, tensor.size(-1))
    return torch.gather(tensor, dim=1, index=gather_index)


def scatter_to_canonical(permuted: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Undo `sample_permutations` by scattering permuted patches back to spatial order."""
    canonical = torch.empty_like(permuted)
    canonical.scatter_(1, permutation.unsqueeze(-1).expand_as(permuted), permuted)
    return canonical


def select_model_for_eval(
    training_model: torch.nn.Module, ema_wrapper: EMA | None
) -> torch.nn.Module:
    """
    Return the EMA model if available and initialised, otherwise unwrap the training model.
    """
    base_model = unwrap_model(training_model)
    if ema_wrapper is None:
        return base_model

    try:
        if hasattr(ema_wrapper, "initted") and not bool(ema_wrapper.initted.item()):
            return base_model
    except Exception:
        # Fall back to EMA weights if the status check fails.
        pass

    return ema_wrapper.ema_model


def load_ema_state(ema_wrapper: EMA | None, state: Any) -> None:
    """
    Load EMA weights from either the new ema_pytorch format or the legacy custom wrapper.
    """
    if ema_wrapper is None or state is None:
        return

    try:
        ema_wrapper.load_state_dict(state, strict=False)
        ema_wrapper.initted.data.fill_(True)
        return
    except Exception:
        pass

    if isinstance(state, dict) and "model" in state:
        ema_wrapper.ema_model.load_state_dict(state["model"], strict=False)
        ema_wrapper.beta = float(state.get("decay", getattr(ema_wrapper, "beta", 0.0)))
        num_updates = state.get("num_updates")
        if num_updates is not None:
            ema_wrapper.step.data.copy_(torch.tensor(int(num_updates), device=ema_wrapper.step.device))
        ema_wrapper.initted.data.fill_(True)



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
    vae_scale_factor: float = 1.0,
    fid_tmp_dir: Optional[str | Path] = None,
    fid_cache_root: Optional[str | Path] = None,
    fid_real_cache_name: Optional[str] = None,
    fid_samples_find_deep: bool = False,
    fid_distributed: bool = True,
    given_sudoku_numbers: Optional[Iterable[int | Sequence[int]]] = None,
) -> dict[str, float]:
    metrics = metrics or {}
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
        return {}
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
                vae=vae,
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
                if online_encoding and vae is not None:
                    with torch.no_grad():
                        images = vae.encode(images).sample() * vae_scale_factor
                perm = sample_permutations(batch_size, model.N_patches, device)
                prefilled, perm, num_prefill = fill_sudoku_patches(
                    patch_tokens=model.patchify(images.contiguous(), 1),
                    permuation=perm,
                    device=device,
                    given_patches=given_numbers_value,
                    img_size=img_height,
                    patch_size=1,
                )

                if not torch.all(num_prefill == num_prefill[0]):
                    raise ValueError("num_prefill must be uniform across the batch.")
                count_int = int(num_prefill[0].item())
                if count_int > 0:
                    history = prefilled[:, :count_int, :]
                    history_idx = perm[:, :count_int]
                    history_latent = model.to_latent(history)
                    mask = torch.ones(batch_size, model.N_patches, dtype=torch.bool, device=device)
                    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
                    mask[batch_indices, history_idx] = False
                else:
                    history = prefilled.new_zeros(batch_size, 0, model.dim_patch)
                    history_latent = prefilled.new_zeros(batch_size, 0, model.dim_latent)
                    history_idx = perm[:, :0]
                    mask = torch.ones(batch_size, model.N_patches, dtype=torch.bool, device=device)

                initial_state = (history, history_latent, history_idx, mask, labels)
                generated, _, _, _ = combo.sample(
                    batch_size=batch_size,
                    greedy=False,
                    initial_state=initial_state,
                )

                pred_digits = mnist_sudoku_evaluator.classify_latents(generated)
                valid = mnist_sudoku_evaluator.is_valid_sudoku(pred_digits).float() # size B, 
                valid_list.append(valid)
                progress_bar.update(1)
            accuracy = torch.cat(valid_list, dim=0).mean().item()
            metrics_dict["accuracy"][ str(given_numbers) ] = accuracy

    model.train()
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
    vae_scale_factor: float = 1.0,
    given_sudoku_numbers: int | None = None,
    log_attention_heatmaps: bool = False,
    sudoku_evaluator: mnist_sudoku_evaluation.MNISTSudokuEvaluation | None = None,
) -> None:
    if save_dir is None:
        return
    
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
    n_cond_tokens = 1 if (use_class_conditioning and labels is not None) else 0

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
    num_prefill = torch.zeros(batch_size, device=device, dtype=torch.long)
    prefilled: torch.Tensor | None = None
    perm: torch.Tensor | None = None

    if given_sudoku_numbers is not None and batch is not None:
        images, label = batch
        batch_size = images.size(0)
        perm = sample_permutations(batch_size, num_patches, device)
        patch_source = images.to(device=device, dtype=param_dtype)
        fill_result = fill_sudoku_patches(
            patch_tokens=model.patchify(patch_source.contiguous(), patch_size),
            permuation=perm,
            device=device,
            given_patches=given_sudoku_numbers,
            img_size=img_size,
            patch_size=patch_size,
            return_cell_mask=request_cell_mask,
        )
        if request_cell_mask:
            prefilled, perm, num_prefill, given_cell_mask = fill_result
        else:
            prefilled, perm, num_prefill = fill_result

    context_factory = amp_context or nullcontext
    with context_factory():
        if prefilled is not None and perm is not None:
            generated_images = torch.zeros(
                batch_size,
                combo.num_channels,
                img_size,
                img_size,
                device=device,
                dtype=param_dtype,
            )
            unique_prefill = torch.unique(num_prefill)
            for count in unique_prefill:
                count_int = int(count.item())
                subset = num_prefill == count
                if not subset.any().item():
                    continue
                sub_batch = int(subset.sum().item())
                sub_perm = perm[subset]
                sub_labels = labels[subset] if labels is not None else None

                if count_int > 0:
                    sub_prefilled = prefilled[subset]
                    history = sub_prefilled[:, :count_int, :]
                    history_idx = sub_perm[:, :count_int]
                    history_latent = model.to_latent(history)
                    mask = torch.ones(sub_batch, num_patches, dtype=torch.bool, device=device)
                    batch_indices = torch.arange(sub_batch, device=device).unsqueeze(1)
                    mask[batch_indices, history_idx] = False
                else:
                    history = torch.zeros(sub_batch, 0, dim_patch, device=device, dtype=param_dtype)
                    history_latent = torch.zeros(sub_batch, 0, model.dim_latent, device=device, dtype=param_dtype)
                    history_idx = sub_perm[:, :0]
                    mask = torch.ones(sub_batch, num_patches, dtype=torch.bool, device=device)

                initial_state = (history, history_latent, history_idx, mask, sub_labels)
                sub_images, _, _, attn = combo.sample(
                    batch_size=sub_batch,
                    greedy=False,
                    initial_state=initial_state,
                    log_attention=log_attention_heatmaps,
                )
                generated_images[subset] = sub_images
                if attention_records is None and attn is not None:
                    attention_records = attn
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

    uses_vae = latent_mode and vae is not None
    dataset_in_latent_space = latent_mode and not online_encoding
    originals: torch.Tensor | None = None
    originals_latent: torch.Tensor | None = None

    if uses_vae:
        if batch is not None:
            images, _ = batch
            originals_latent = images.to(device=device, dtype=param_dtype)
            if online_encoding:
                with torch.no_grad():
                    originals_latent = vae.encode(originals_latent).sample() * vae_scale_factor
            originals = decode(vae, originals_latent, output_range="unit").cpu()

        reconstructions = decode(vae, recon, output_range="unit").cpu().clone()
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
    classifier_path = None
    if eval_metrics_cfg is not None:
        classifier_path = getattr(eval_metrics_cfg, "accuracy", None)
    if classifier_path:
        resolved_classifier_path = to_absolute_path(str(classifier_path))
        sudoku_evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
            classifier_path=resolved_classifier_path,
            device=device,
        )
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
    if online_encoding and not latent_mode:
        raise ValueError("trainer.online_encoding=True requires cfg.latent=True.")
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
        vae.eval()
        for param in vae.parameters():
            param.requires_grad_(False)
        vae_scale_factor = get_vae_scale_factor(vae, default=0.2325)
    if latent_mode and vae is None:
        raise ValueError("Latent mode enabled but no VAE configured.")
    if distributed:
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

    fid_reference_path = OmegaConf.select(cfg, "data.fid_dataset", default=None)
    print(f"FID reference dataset path: {fid_reference_path}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters()},
        ],
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        eps=cfg.optim.eps,
        weight_decay=cfg.optim.weight_decay,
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

            module_to_load = unwrap_model(model)
            model_state = checkpoint_payload.get("model")
            if model_state is None:
                raise KeyError("Checkpoint payload did not contain 'model' state.")
            module_to_load.load_state_dict(model_state, strict=load_strict)

            optimizer_state = checkpoint_payload.get("optimizer")
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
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
        model_to_save = unwrap_model(model)
        # Safely try to include EMA state if the variable exists in the enclosing
        # scope. Use try/except to avoid NameError if EMA wasn't created.
        ema_state = None
        try:
            if ema_model is not None:
                ema_state = ema_model.state_dict()
        except NameError:
            ema_state = None

        checkpoint_payload = {
            "step": step,
            "model": model_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "ema": ema_state,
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

    model.train()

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
        elif use_class_conditioning:
            raise ValueError("Class conditioning enabled but training dataset did not provide labels.")

        with amp_context():
            # images are B,C,H,W; pass directly
            canvas = images.contiguous()
            # optionally encode to latents online instead of via the dataset
            if latent_mode and online_encoding:
                with torch.no_grad():
                    # ugly hack to adapt to MNIST vae with unit input range
                    canvas = vae.encode(images).sample() * vae_scale_factor
            module_ref = unwrap_model(model)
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
            try:
                # Route the gradient-producing pass through the wrapped DDP module.
                loss = model(**forward_train_kwargs)
            except TypeError as exc:
                # Backward-compatible fallback for generator variants without forward dispatch.
                if "return_train_loss" not in str(exc):
                    raise
                loss = module_ref.train_step(**train_step_kwargs)

        optimizer.zero_grad(set_to_none=True)
        loss = loss.float()
        loss.backward()
        optimizer.step()
        ema_model.update()
        step_scheduler_on_step(scheduler, scheduler_interval)
        

        reduced_loss = reduce_tensor(loss.detach(), world_size) if distributed else loss.detach()
        scalar_loss = reduced_loss.item()

        if is_main_process and global_step % cfg.trainer.log_interval == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = {
                "train/loss": scalar_loss,
                "train/lr": current_lr,
            }
            print(f"Step {global_step}: train_loss = {scalar_loss:.6f}, lr = {current_lr:.6e}")
            if wandb_run is not None:
                wandb_run.log(train_metrics, step=global_step)

        

        should_eval = global_step % eval_interval == 0
        should_log_images = (
            num_eval_images > 0 and global_step % log_img_interval == 0
        )
        logged_images_this_step = False

        if should_eval:
            logged_images_this_step = True
            local_val_loss: Optional[float] = None
            ema_eval_model = select_model_for_eval(model, ema_model)
            data_cfg = cfg.get("data", None)
            given_numbers_cfg = data_cfg.get("given_numbers", None) if data_cfg is not None else None
            given_sudoku_numbers = (
                OmegaConf.to_object(given_numbers_cfg)
                if OmegaConf.is_config(given_numbers_cfg)
                else given_numbers_cfg
            )
            metrics = evaluate(
                ema_eval_model,
                val_loader,
                device,
                num_images=cfg.trainer.get("num_fid_eval_images", 50000),
                vae=vae,
                real_dataset_path=fid_reference_path,
                metrics=cfg.trainer.get("eval_metrics", {}),
                img_height=img_size,
                img_width=img_size,
                batch_size=cfg.trainer.get("eval_batch_size", 64),
                online_encoding=online_encoding,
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
                    print(f"[Eval] Step {global_step}: Inception Score = {inception_score_mean:.6f} ± {inception_score_std:.6f}")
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
                        # log accuracy for each difficulty level if available
                        for difficulty, acc_value in accuracy.items():
                            wandb_run.log({f"eval/Accuracy_{difficulty}": acc_value}, step=global_step)
                if num_eval_images > 0:
                    try:
                        batch = next(iter(val_loader))
                        if online_encoding and latent_mode:
                            images, labels = batch
                            images = images.to(device=device, dtype=next(model.parameters()).dtype)
                            with torch.no_grad():
                                images = vae.encode(images).sample() * vae_scale_factor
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
                        vae_scale_factor=vae_scale_factor,
                        given_sudoku_numbers=65,
                        log_attention_heatmaps=log_attention_heatmaps,
                        sudoku_evaluator=sudoku_evaluator,
                    )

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
                            images = vae.encode(images).sample() * vae_scale_factor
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
                    num_classes=int(meta["n_classes"]),
                    amp_context=amp_context,
                    wandb_run=wandb_run,
                    latent_mode=latent_mode,
                    online_encoding=online_encoding,
                    vae_scale_factor=vae_scale_factor,
                    given_sudoku_numbers=65,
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
