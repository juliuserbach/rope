"""
Entry point for generator pre-training experiments.
Uses Hydra to compose hierarchical configuration files under the config/ tree.
"""

from pathlib import Path
from typing import Any, Callable, Optional, Tuple
import math

from contextlib import nullcontext
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import wandb

from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator
from src.diffusion_loss import FlowMatchLoss
from data.sudoku_dataloader import SimpleMnistSudokuDataset

WandbRun = Any


def make_amp_context(device: torch.device, precision: str) -> Callable[[], Any]:
    precision = (precision or "fp32").lower()
    if device.type == "cuda" and precision in {"bf16", "bfloat16"}:
        return lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext


def setup_wandb(logging_cfg: DictConfig | None, resolved_cfg: dict[str, Any]) -> Optional[WandbRun]:
    if logging_cfg is None:
        return None
    name = str(getattr(logging_cfg, "name", "")).lower()
    if name != "wandb":
        return None

    init_kwargs: dict[str, Any] = {}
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


def unpatchify(patches: torch.Tensor, patch_size: int, channels: int) -> torch.Tensor:
    """
    Convert patch tokens back to images.
    Args:
        patches: (B, N, patch_size * patch_size * channels)
    Returns:
        Images as (B, C, H, W).
    """
    bsz, num_patches, dim = patches.shape
    grid = int(num_patches**0.5)
    assert grid * grid == num_patches, "Number of patches must form a square grid."
    assert dim == patch_size * patch_size * channels, "Patch dimension mismatch in unpatchify."

    patches = patches.view(bsz, grid, grid, patch_size, patch_size, channels)
    patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
    images = patches.view(bsz, channels, grid * patch_size, grid * patch_size)
    return images


@torch.no_grad()
def evaluate(
    model: ArbitraryOrderGenerator,
    loader: DataLoader,
    device: torch.device,
    num_patches: int,
    dim_patch: int,
    amp_context: Callable[[], Any] | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    use_class_conditioning = getattr(model, "use_class_conditioning", True)

    for batch in loader:
        images, labels = batch[0], None
        images = images.to(device)
        if labels is not None:
            labels = labels.to(device=device, dtype=torch.long)
        elif use_class_conditioning:
            raise ValueError("Class conditioning enabled but dataset did not provide labels.")

        context_factory = amp_context or nullcontext
        with context_factory():
            canvas = images.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            patch_latents = model.canvas_to_latent(canvas)     # (B, N, D)
            patch_tokens = model.patchify(canvas, model.patch_size)  # (B, N, dim_patch)

            perm = sample_permutations(images.size(0), num_patches, device)
            ordered_latents = gather_by_permutation(patch_latents, perm)
            ordered_tokens = gather_by_permutation(patch_tokens, perm)

            loss = model.train_step(
                history=ordered_latents,
                history_idx=perm,
                query_idx=perm,
                condition=labels,
                target=ordered_tokens,
            )
        total_loss += loss.float().item()
        total_batches += 1

    model.train()
    return total_loss / max(total_batches, 1)


@torch.no_grad()
def log_eval_samples(
    global_step: int,
    model: ArbitraryOrderGenerator,
    batch: Any,
    given_numbers: int,
    device: torch.device,
    num_patches: int,
    dim_patch: int,
    patch_size: int,
    img_channels: int,
    save_dir: Path,
    num_images: int = 4,
    amp_context: Callable[[], Any] | None = None,
    wandb_run: Optional[WandbRun] = None,
) -> None:
    if save_dir is None:
        return

    images, labels = batch[0], None
    batch_size = images.size(0)
    use_class_conditioning = getattr(model, "use_class_conditioning", True)
    if labels is not None:
        labels = labels.to(device=device, dtype=torch.long)
    elif use_class_conditioning:
        raise ValueError("Class conditioning enabled but dataset did not provide labels.")

    was_training = model.training
    model.eval()

    perm = sample_permutations(batch_size, num_patches, device)
    param_dtype = next(model.parameters()).dtype
    latent_dtype = param_dtype
    patch_dtype = param_dtype
    generated_latents = torch.zeros(
        batch_size, num_patches, model.dim_latent, device=device, dtype=latent_dtype
    )
    generated_patches = torch.zeros(
        batch_size, num_patches, dim_patch, device=device, dtype=patch_dtype
    )
    context_factory = amp_context or nullcontext

    # fill the patches that correspond to the provided Sudoku givens with ground truth
    with context_factory():
        canvas = images.permute(0, 2, 3, 1).contiguous().to(device)  # (B, H, W, C)
        patch_latents = model.canvas_to_latent(canvas)     # (B, N, D)
        patch_tokens = model.patchify(canvas, model.patch_size)  # (B, N, dim_patch)

    grid_side = int(math.isqrt(num_patches))
    if grid_side * grid_side != num_patches:
        raise ValueError("Number of patches must form a square grid.")
    sudoku_side = 9
    if grid_side % sudoku_side != 0:
        raise ValueError("Patch grid resolution must be divisible by the Sudoku grid.")
    patches_per_cell_side = grid_side // sudoku_side
    patches_per_cell = patches_per_cell_side * patches_per_cell_side
    given_cells = max(0, min(int(given_numbers), sudoku_side * sudoku_side))
    num_prefill = min(given_cells * patches_per_cell, num_patches)

    if num_prefill > 0:
        cell_patch_indices = torch.empty(
            sudoku_side * sudoku_side,
            patches_per_cell,
            dtype=torch.long,
            device=device,
        )
        idx = 0
        for row in range(sudoku_side):
            row_start = row * patches_per_cell_side
            for col in range(sudoku_side):
                col_start = col * patches_per_cell_side
                patch_rows = torch.arange(
                    row_start, row_start + patches_per_cell_side, device=device
                ).unsqueeze(1)
                patch_cols = torch.arange(
                    col_start, col_start + patches_per_cell_side, device=device
                ).unsqueeze(0)
                cell_patch_indices[idx] = (patch_rows * grid_side + patch_cols).reshape(-1)
                idx += 1

        for b in range(batch_size):
            base_perm = perm[b].clone()
            chosen_cells = torch.randperm(cell_patch_indices.size(0), device=device)[:given_cells]
            prefill_indices = cell_patch_indices[chosen_cells].reshape(-1)
            shuffle_order = torch.randperm(prefill_indices.numel(), device=device)
            prefill_indices = prefill_indices[shuffle_order]
            keep_mask = torch.ones(num_patches, dtype=torch.bool, device=device)
            keep_mask[prefill_indices] = False
            remaining = base_perm[keep_mask[base_perm]]
            perm[b, :num_prefill] = prefill_indices
            perm[b, num_prefill:] = remaining

        batch_idx = torch.arange(batch_size, device=device).unsqueeze(1)
        prefill_idx = perm[:, :num_prefill]
        generated_latents[:, :num_prefill, :] = patch_latents[batch_idx, prefill_idx, :]
        generated_patches[:, :num_prefill, :] = patch_tokens[batch_idx, prefill_idx, :]

    with context_factory():
        for seq_idx in range(num_prefill, num_patches):
            history_latents = generated_latents[:, :seq_idx, :]
            history_indices = perm[:, :seq_idx]
            query_indices = perm[:, seq_idx: seq_idx + 1]
            sampled_patch, sampled_patch_latent = model.generate(
                history=history_latents,
                history_idx=history_indices,
                query_idx=query_indices,
                condition=labels,
            )
            generated_patches[:, seq_idx, :] = sampled_patch.squeeze(1)
            generated_latents[:, seq_idx, :] = sampled_patch_latent.squeeze(1)

    canonical_patches = scatter_to_canonical(generated_patches, perm)

    recon = unpatchify(canonical_patches, patch_size, img_channels).clamp(0.0, 1.0)

    if was_training:
        model.train()

    num_to_save = min(num_images, images.size(0))
    if num_to_save == 0:
        return

    save_dir_step = save_dir / f"step_{global_step:06d}"
    save_dir_step.mkdir(parents=True, exist_ok=True)

    originals = images.cpu()
    reconstructions = recon.cpu()

    logged_images: list[wandb.Image] | None = [] if wandb_run is not None else None
    for idx in range(num_to_save):
        comparison = torch.stack([originals[idx], reconstructions[idx]], dim=0)
        sample_path = save_dir_step / f"sample_{idx:02d}.png"
        save_image(comparison, sample_path, nrow=2)
        if logged_images is not None:
            logged_images.append(wandb.Image(str(sample_path)))

    print(f"[Eval] Saved {num_to_save} sample pairs to {save_dir_step}")

    if wandb_run is not None and logged_images:
        wandb_run.log({"eval/samples": logged_images}, step=global_step)

@hydra.main(config_path="config", config_name="sudoku_generator", version_base=None)
def main(cfg: DictConfig) -> None:
    # Display the fully-resolved configuration for quick inspection.
    print(OmegaConf.to_yaml(cfg, resolve=True))

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    precision = str(getattr(cfg.trainer, "precision", "fp32")).lower()
    amp_context = make_amp_context(device, precision)
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    wandb_run = setup_wandb(getattr(cfg, "logging", None), resolved_cfg)

    checkpoint_cfg = None
    ckpt_dir = None
    if isinstance(cfg.trainer, DictConfig) and "checkpoint" in cfg.trainer:
        checkpoint_cfg = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)
        if checkpoint_cfg.get("enabled", True):
            ckpt_dir = Path(checkpoint_cfg.get("dir", "checkpoints")).expanduser().resolve()
        else:
            checkpoint_cfg = None

    img_size = cfg.model.img_size
    patch_size = cfg.model.patch_size
    num_patches = (img_size // patch_size) ** 2
    dim_patch = cfg.model.img_chs * patch_size * patch_size
    dim_latent = cfg.model.dim_latent
    assert dim_patch % (patch_size * patch_size) == 0, "token_dim must equal patch_size^2 * channels."
    img_channels = dim_patch // (patch_size * patch_size)
    use_class_conditioning = bool(getattr(cfg.model, "use_class_conditioning", True))

    samples_dir = Path(cfg.run.output_dir) / "eval_samples"
    num_eval_images = int(getattr(cfg.trainer, "num_eval_samples", 4))

    decoder = ArbitraryOrderDecoder(
        dim_latent=dim_latent,
        depth=cfg.model.decoder_depth,
        heads=cfg.model.decoder_num_heads,
        ff_mult=cfg.model.mlp_ratio,
        dropout=getattr(cfg.model, "dropout", 0.0),
        flash=getattr(cfg.model, "flash_attention", True),
    )
    model = ArbitraryOrderGenerator(
        decoder=decoder,
        N_patches=num_patches,
        patch_size=patch_size,
        n_classes=cfg.model.n_classes,
        dim_latent=dim_latent,
        dim_patch=dim_patch,
        positional_embedding=getattr(cfg.model, "positional_embedding", "learned"),
        num_diffusion_steps=cfg.model.num_diffusion_steps,
        diffusion_depth=cfg.model.diffusion_depth,
        use_class_conditioning=use_class_conditioning,
    ).to(device)
    # print the number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params / 1e6:.2f} million parameters.")
    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ]
    )
    train_dataset = SimpleMnistSudokuDataset(
        split="train",
        givens_range=(0,0),
        data_root=cfg.data.data_root,
        mnist_resize=cfg.data.train.dataset.mnist_resize,
    )
    val_dataset = SimpleMnistSudokuDataset(
        split="test",
        givens_range=(0,0),
        data_root=cfg.data.data_root,
        mnist_resize=cfg.data.train.dataset.mnist_resize,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.trainer.batch_size,
        shuffle=True,
        num_workers=cfg.trainer.num_workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.trainer.batch_size,
        shuffle=False,
        num_workers=cfg.trainer.num_workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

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

    def maybe_save_checkpoint(step: int, *, is_final: bool = False) -> None:
        if checkpoint_cfg is None or ckpt_dir is None:
            return
        if not is_final:
            interval = int(checkpoint_cfg.get("interval", 0))
            if interval <= 0 or step % interval != 0:
                return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tag = "final" if is_final else f"step_{step:06d}"
        ckpt_path = ckpt_dir / f"checkpoint_{tag}.pt"
        checkpoint_payload = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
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
        print(f"[Checkpoint] Saved checkpoint to {ckpt_path}")

    model.train()
    train_iter = iter(train_loader)

    last_step = 0
    for global_step in range(1, cfg.trainer.max_steps + 1):
        last_step = global_step
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        images, labels = batch[0], None
        images = images.to(device)
        if labels is not None:
            labels = labels.to(device=device, dtype=torch.long)
        elif use_class_conditioning:
            raise ValueError("Class conditioning enabled but training dataset did not provide labels.")
        assert images.size(2) == img_size and images.size(3) == img_size, \
            f"Input image size mismatch, expected {img_size}x{img_size}, got {images.size(2)}x{images.size(3)}."
        with amp_context():
            canvas = images.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            patch_latents = model.canvas_to_latent(canvas)     # (B, N, D)
            patch_tokens = model.patchify(canvas, model.patch_size)  # (B, N, dim_patch)

            perm = sample_permutations(images.size(0), num_patches, device)
            ordered_latents = gather_by_permutation(patch_latents, perm)
            ordered_tokens = gather_by_permutation(patch_tokens, perm)

            # compute teacher forcing training loss
            loss = model.train_step(
                history=ordered_latents,
                history_idx=perm,
                query_idx=perm,
                condition=labels,
                target=ordered_tokens,
            )

        optimizer.zero_grad(set_to_none=True)
        loss = loss.float()
        loss.backward()
        optimizer.step()
        step_scheduler_on_step(scheduler, scheduler_interval)

        if global_step % cfg.trainer.log_interval == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = {
                "train/loss": loss.item(),
                "train/lr": current_lr,
            }
            print(f"Step {global_step}: train_loss = {loss.item():.6f}, lr = {current_lr:.6e}")
            if wandb_run is not None:
                wandb_run.log(train_metrics, step=global_step)

        if global_step % cfg.trainer.eval_interval == 0:
            val_loss = evaluate(
                model,
                val_loader,
                device,
                num_patches,
                dim_patch,
                amp_context=amp_context,
            )
            print(f"[Eval] Step {global_step}: val_loss = {val_loss:.6f}")
            if wandb_run is not None:
                wandb_run.log({"eval/loss": val_loss}, step=global_step)
            if num_eval_images > 0:
                sample_batch = next(iter(val_loader))
                log_eval_samples(
                    global_step=global_step,
                    model=model,
                    batch=sample_batch,
                    given_numbers=60,
                    device=device,
                    num_patches=num_patches,
                    dim_patch=dim_patch,
                    patch_size=patch_size,
                    img_channels=img_channels,
                    save_dir=samples_dir,
                    num_images=num_eval_images,
                    amp_context=amp_context,
                    wandb_run=wandb_run,
                )
            step_scheduler_on_epoch(
                scheduler=scheduler,
                interval=scheduler_interval,
                monitor=scheduler_monitor,
                metrics={"val_loss": val_loss},
            )
        maybe_save_checkpoint(global_step)

    if checkpoint_cfg is not None and checkpoint_cfg.get("save_on_exit", False):
        maybe_save_checkpoint(last_step, is_final=True)

    if wandb_run is not None:
        wandb_run.finish()

if __name__ == "__main__":
    main()
