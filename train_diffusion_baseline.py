"""
Train a DiT baseline on MNIST using a flow matching objective.
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from hydra.utils import instantiate

from external.DiT.models import DiT


def _flow_matching_batch_loss(
    model: DiT,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-example flow matching loss for a batch.
    """
    batch_size = images.size(0)
    timesteps = torch.rand(batch_size, 1, device=images.device, dtype=images.dtype)
    t_broadcast = timesteps.view(batch_size, 1, 1, 1)
    noise = torch.randn_like(images)
    xt = t_broadcast * noise + (1.0 - t_broadcast) * images
    preds = model(xt, timesteps.squeeze(-1), y=labels)
    target_velocity = noise - images
    per_example = ((preds - target_velocity) ** 2).flatten(1).mean(dim=1)
    return per_example


@torch.no_grad()
def evaluate(
    model: DiT,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Evaluate average flow matching loss over a dataloader.
    """
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device=device, dtype=torch.long, non_blocking=True)
        per_example = _flow_matching_batch_loss(model, images, labels)
        total_loss += per_example.sum().item()
        total_examples += per_example.numel()

    if was_training:
        model.train()
    return total_loss / max(total_examples, 1)


@torch.no_grad()
def log_eval_samples(
    global_step: int,
    model: DiT,
    device: torch.device,
    img_size: int,
    num_classes: int,
    num_steps: int,
    save_dir: Path,
    num_images: int = 4,
    temperature: float = 1.0,
) -> None:
    """
    Generate and store example samples for quick qualitative inspection using
    the learned flow field.
    """
    if num_images <= 0 or save_dir is None:
        return

    was_training = model.training
    model.eval()

    num_to_sample = num_images
    labels = torch.arange(num_to_sample, device=device, dtype=torch.long) % num_classes
    samples = torch.randn(
        num_to_sample, model.in_channels, img_size, img_size, device=device
    ) * temperature
    t_schedule = torch.linspace(1.0, 0.0, steps=num_steps + 1, device=device)
    for idx in range(num_steps):
        t_cur = t_schedule[idx]
        t_next = t_schedule[idx + 1]
        dt = t_next - t_cur
        t_batch = torch.full((num_to_sample,), t_cur, device=device, dtype=samples.dtype)
        velocity = model(samples, t_batch, y=labels)
        samples = samples + dt * velocity

    samples = (samples.clamp(-1.0, 1.0) + 1.0) * 0.5  # back to [0, 1]
    samples = samples.cpu()

    save_dir_step = save_dir / f"step_{global_step:06d}"
    save_dir_step.mkdir(parents=True, exist_ok=True)

    # Arrange roughly square grid.
    nrow = int(num_to_sample**0.5)
    nrow = max(nrow, 1)
    save_image(samples, save_dir_step / "samples.png", nrow=nrow)

    if was_training:
        model.train()


@hydra.main(config_path="config", config_name="diffusion", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)

    checkpoint_cfg = None
    ckpt_dir = None
    if isinstance(cfg.trainer, DictConfig) and "checkpoint" in cfg.trainer:
        checkpoint_cfg = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)
        if checkpoint_cfg.get("enabled", True):
            ckpt_dir = Path(checkpoint_cfg.get("dir", "checkpoints")).expanduser().resolve()
        else:
            checkpoint_cfg = None

    model_cfg = cfg.model

    img_size = int(model_cfg.img_size)
    patch_size = int(model_cfg.patch_size)
    img_channels = int(model_cfg.img_chs)
    num_classes = int(model_cfg.n_classes)

    samples_dir = Path(cfg.run.output_dir) / "eval_samples"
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

    dit_hidden_size = int(model_cfg.dit_hidden_size)
    dit_depth = int(model_cfg.dit_depth)
    dit_heads = int(model_cfg.dit_heads)
    dit_mlp_ratio = float(model_cfg.mlp_ratio)
    class_dropout_prob = float(model_cfg.label_drop_prob)
    learn_sigma = bool(model_cfg.learn_sigma)
    num_flow_steps = int(model_cfg.num_diffusion_steps)
    assert num_flow_steps > 0, "model.num_diffusion_steps must be a positive integer."

    assert (
        img_size % patch_size == 0
    ), "img_size must be divisible by patch_size for DiT patch embedding."

    model = DiT(
        input_size=img_size,
        patch_size=patch_size,
        in_channels=img_channels,
        hidden_size=dit_hidden_size,
        depth=dit_depth,
        num_heads=dit_heads,
        mlp_ratio=dit_mlp_ratio,
        class_dropout_prob=class_dropout_prob,
        num_classes=num_classes,
        learn_sigma=learn_sigma,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params / 1e6:.2f}M parameters.")

    def build_loader(
        dataset,
        loader_cfg,
        *,
        default_shuffle: bool,
        default_drop_last: bool,
    ) -> DataLoader:
        cfg_dict = {}
        if loader_cfg is not None:
            cfg_dict = OmegaConf.to_container(loader_cfg, resolve=True) or {}
        if not isinstance(cfg_dict, dict):
            raise TypeError("cfg.data.*.loader must resolve to a mapping when provided.")
        cfg_dict = dict(cfg_dict)
        batch_size = cfg_dict.pop("batch_size", cfg.trainer.batch_size)
        shuffle = cfg_dict.pop("shuffle", default_shuffle)
        drop_last = cfg_dict.pop("drop_last", default_drop_last)
        num_workers = cfg_dict.pop("num_workers", cfg.trainer.num_workers)
        pin_memory = cfg_dict.pop("pin_memory", device.type == "cuda")
        collate_cfg = cfg_dict.pop("collate_fn", None)
        sampler_cfg = cfg_dict.pop("sampler", None)

        if collate_cfg is not None:
            if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
                collate_fn = instantiate(collate_cfg)
            else:
                collate_fn = collate_cfg
            cfg_dict["collate_fn"] = collate_fn

        if sampler_cfg is not None:
            if isinstance(sampler_cfg, dict) and "_target_" in sampler_cfg:
                sampler = instantiate(sampler_cfg, dataset=dataset)
            else:
                sampler = sampler_cfg
            cfg_dict["sampler"] = sampler
            shuffle = False
        if num_workers > 0:
            cfg_dict.setdefault("persistent_workers", True)
            cfg_dict.setdefault("prefetch_factor", 2)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            **cfg_dict,
        )

    train_dataset_cfg = OmegaConf.select(cfg, "data.train.dataset", default=None)
    val_dataset_cfg = OmegaConf.select(cfg, "data.val.dataset", default=None)

    fallback_transform = None

    if train_dataset_cfg is not None:
        train_dataset = instantiate(train_dataset_cfg)
    else:
        fallback_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * img_channels, std=[0.5] * img_channels),
            ]
        )
        train_dataset = datasets.MNIST(
            root="data/MNIST", train=True, download=True, transform=fallback_transform
        )

    if val_dataset_cfg is not None:
        val_dataset = instantiate(val_dataset_cfg)
    else:
        if train_dataset_cfg is not None:
            raise ValueError("cfg.data.val.dataset must be provided when using a custom dataset.")
        val_dataset = datasets.MNIST(
            root="data/MNIST", train=False, download=True, transform=fallback_transform
        )

    train_loader_cfg = OmegaConf.select(cfg, "data.train.loader", default=None)
    val_loader_cfg = OmegaConf.select(cfg, "data.val.loader", default=None)

    train_loader = build_loader(
        train_dataset,
        train_loader_cfg,
        default_shuffle=True,
        default_drop_last=True,
    )
    val_loader = build_loader(
        val_dataset,
        val_loader_cfg,
        default_shuffle=False,
        default_drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        eps=cfg.optim.eps,
        weight_decay=cfg.optim.weight_decay,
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
            images, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, labels = next(train_iter)

        images = images.to(device, non_blocking=True)
        labels = labels.to(device=device, dtype=torch.long, non_blocking=True)

        per_example_loss = _flow_matching_batch_loss(model, images, labels)
        loss = per_example_loss.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if global_step % cfg.trainer.log_interval == 0:
            print(f"Step {global_step}: train_loss = {loss.item():.6f}")

        should_eval = eval_interval is not None and global_step % eval_interval == 0
        should_log_images = (
            num_eval_images > 0
            and log_img_interval is not None
            and global_step % log_img_interval == 0
        )
        logged_images_this_step = False

        if should_eval:
            logged_images_this_step = True
            val_loss = evaluate(model, val_loader, device)
            print(f"[Eval] Step {global_step}: val_loss = {val_loss:.6f}")
            if num_eval_images > 0:
                log_eval_samples(
                    global_step=global_step,
                    model=model,
                    device=device,
                    img_size=img_size,
                    num_classes=num_classes,
                    num_steps=num_flow_steps,
                    save_dir=samples_dir,
                    num_images=num_eval_images,
                )

        if should_log_images and not logged_images_this_step:
            log_eval_samples(
                global_step=global_step,
                model=model,
                device=device,
                img_size=img_size,
                num_classes=num_classes,
                num_steps=num_flow_steps,
                save_dir=samples_dir,
                num_images=num_eval_images,
            )

        maybe_save_checkpoint(global_step)

    if checkpoint_cfg is not None and checkpoint_cfg.get("save_on_exit", False):
        maybe_save_checkpoint(last_step, is_final=True)


if __name__ == "__main__":
    main()
