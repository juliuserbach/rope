"""
Standalone script to generate samples from a trained generator checkpoint.

This reuses the sampling utilities from the training script but does not
require input images. It restores the generator + diffusion head from a
checkpoint, performs autoregressive sampling over patches, and saves the
resulting images.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import torch
from torchvision import transforms
from torchvision.utils import save_image

if TYPE_CHECKING:
    from src.decoder_generator import ArbitraryOrderGenerator
    from src.diffusion_loss import FlowMatchLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate samples from a checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a checkpoint_{step}.pt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save generated samples.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Number of samples to draw. Defaults to len(labels) or 16 if labels are omitted.",
    )
    parser.add_argument(
        "--labels",
        type=int,
        nargs="*",
        default=None,
        help="Optional class labels to condition on. If omitted, labels are sampled uniformly.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g. 'cuda', 'cuda:1', 'cpu').",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale for the diffusion sampler.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--nrow",
        type=int,
        default=None,
        help="Number of images per row in the saved grid (defaults to sqrt(num-images)).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="sample",
        help="Filename prefix for individual sample images.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="If set, save a patch-by-patch animation per sample.",
    )
    parser.add_argument(
        "--video-format",
        type=str,
        default="gif",
        choices=("gif",),
        help="Video format to use for animations (currently only gif).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="Animation frame rate when saving videos.",
    )
    return parser.parse_args()


def build_models_from_config(
    config: dict,
    device: torch.device,
) -> tuple["ArbitraryOrderGenerator", "FlowMatchLoss", dict]:
    from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator
    from src.diffusion_loss import FlowMatchLoss
    model_cfg = dict(config.get("model", {}))

    # Fall back to duplicated top-level keys if necessary.
    img_size = model_cfg.get("img_size", config.get("img_size"))
    patch_size = model_cfg.get("patch_size", config.get("patch_size"))
    dim_patch_cfg = model_cfg.get("token_dim", config.get("token_dim"))
    img_channels = model_cfg.get("img_chs", config.get("img_chs"))
    dim_latent = model_cfg.get("dim_latent", config.get("dim_latent"))
    num_diff_steps = model_cfg.get("num_diffusion_steps", config.get("num_diffusion_steps"))
    n_classes = model_cfg.get("n_classes", config.get("n_classes"))
    use_class_conditioning = model_cfg.get(
        "use_class_conditioning",
        config.get("use_class_conditioning", True),
    )

    if None in (img_size, patch_size, dim_latent, num_diff_steps, n_classes):
        raise ValueError("Checkpoint config is missing required model fields.")

    num_patches_side = img_size // patch_size
    num_patches = num_patches_side * num_patches_side
    patch_area = patch_size * patch_size

    inferred_dim_patch = None
    if img_channels is not None:
        inferred_dim_patch = img_channels * patch_area
    if dim_patch_cfg is not None:
        if inferred_dim_patch is None:
            inferred_dim_patch = dim_patch_cfg
            img_channels = dim_patch_cfg // patch_area
        elif dim_patch_cfg != inferred_dim_patch:
            raise ValueError(
                "token_dim disagrees with patch_size^2 * img_chs; please ensure the checkpoint config is consistent."
            )

    if inferred_dim_patch is None:
        raise ValueError("Unable to infer patch embedding dimension; set img_chs or token_dim in the checkpoint config.")

    dim_patch = inferred_dim_patch
    if dim_patch % patch_area != 0:
        raise ValueError("Patch embedding dimension must be divisible by patch_size**2.")
    img_channels = dim_patch // patch_area

    decoder = ArbitraryOrderDecoder(
        dim_latent=dim_latent,
        depth=model_cfg.get("decoder_depth", 6),
        heads=model_cfg.get("decoder_num_heads", 8),
        ff_mult=model_cfg.get("mlp_ratio", 4),
        dropout=model_cfg.get("dropout", 0.0),
        flash=model_cfg.get("flash_attention", False),
    )
    generator = ArbitraryOrderGenerator(
        decoder=decoder,
        N_patches=num_patches,
        patch_size=patch_size,
        n_classes=n_classes,
        dim_latent=dim_latent,
        dim_patch=dim_patch,
        positional_embedding=model_cfg.get("positional_embedding", "learned"),
        use_class_conditioning=use_class_conditioning,
    ).to(device)

    flow_head = FlowMatchLoss(
        target_channels=dim_patch,
        z_channels=dim_latent,
        depth=model_cfg.get("diffusion_depth", 4),
        width=model_cfg.get("diffusion_width", 256),
        num_sampling_steps=num_diff_steps,
        grad_checkpointing=model_cfg.get("grad_checkpointing", False),
    ).to(device)

    model_meta = dict(
        img_size=img_size,
        patch_size=patch_size,
        num_patches=num_patches,
        dim_patch=dim_patch,
        dim_latent=dim_latent,
        img_channels=img_channels,
        n_classes=n_classes,
        use_class_conditioning=bool(use_class_conditioning),
    )
    return generator, flow_head, model_meta


def sample_permutations(batch_size: int, num_patches: int, device: torch.device) -> torch.Tensor:
    """Return a batch of random permutations as LongTensor of shape (B, N)."""
    return torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=-1)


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
    batch, num_patches, dim = patches.shape
    grid = int(math.isqrt(num_patches))
    if grid * grid != num_patches:
        raise ValueError("Number of patches must form a square grid.")
    if dim != patch_size * patch_size * channels:
        raise ValueError("Patch dimension mismatch in unpatchify.")

    patches = patches.view(batch, grid, grid, patch_size, patch_size, channels)
    patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
    images = patches.view(batch, channels, grid * patch_size, grid * patch_size)
    return images


def prepare_labels(
    labels: Sequence[int] | None,
    num_images: int,
    device: torch.device,
    n_classes: int,
    use_class_conditioning: bool,
) -> torch.Tensor | None:
    if not use_class_conditioning:
        if labels:
            print("[Warning] Ignoring provided labels because the model is classifier-free.")
        return None
    if not labels:
        return torch.randint(
            low=0,
            high=n_classes,
            size=(num_images,),
            device=device,
            dtype=torch.long,
        )
    label_list = [int(labels[i % len(labels)]) for i in range(num_images)]
    return torch.tensor(label_list, device=device, dtype=torch.long)


@torch.no_grad()
def sample_images(
    model: "ArbitraryOrderGenerator",
    flow_head: "FlowMatchLoss",
    num_images: int,
    labels: Optional[torch.Tensor],
    num_patches: int,
    dim_patch: int,
    img_channels: int,
    patch_size: int,
    cfg_scale: float,
    use_class_conditioning: bool,
    record_frames: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = next(model.parameters()).device
    if labels is not None:
        labels = labels.to(device=device, dtype=torch.long)
        batch_size = labels.shape[0]
    else:
        if use_class_conditioning:
            raise ValueError("Class-conditioned sampling requires labels, but none were provided.")
        batch_size = num_images
    dtype = next(model.parameters()).dtype

    perm = sample_permutations(batch_size, num_patches, device)
    generated_latents = torch.ones(batch_size, num_patches, model.dim_latent, device=device, dtype=dtype) * 0.5
    generated_patches = torch.ones(batch_size, num_patches, dim_patch, device=device, dtype=dtype) * 0.5
    frames: list[torch.Tensor] = [] if record_frames else None

    model.eval()
    flow_head.eval()

    for seq_idx in range(num_patches):
        history_latents = generated_latents[:, :seq_idx, :]
        history_indices = perm[:, :seq_idx]
        query_indices = perm[:, seq_idx : seq_idx + 1]

        preds = model(
            history=history_latents,
            history_idx=history_indices,
            query_idx=query_indices,
            condition=labels,
            causal=False,
        )
        cond_latents = preds[:, 0, :]
        sampled_patch = flow_head.sample(cond_latents, cfg=cfg_scale).to(dtype=dtype)
        generated_patches[:, seq_idx, :] = sampled_patch
        generated_latents[:, seq_idx, :] = model.to_latent(sampled_patch).to(dtype=dtype)
        if record_frames:
            canonical_partial = scatter_to_canonical(generated_patches, perm)
            frame = unpatchify(canonical_partial, patch_size, img_channels).clamp(0.0, 1.0)
            frames.append(frame.detach().cpu())

    canonical_patches = scatter_to_canonical(generated_patches, perm)
    recon = unpatchify(canonical_patches, patch_size, img_channels).clamp(0.0, 1.0)
    stacked_frames = torch.stack(frames, dim=0) if record_frames else None
    return recon, stacked_frames


def save_animation(
    frames: torch.Tensor,
    path: Path,
    fps: float,
) -> None:
    if frames.ndim != 4:
        raise ValueError("Expected frames tensor with shape (steps, C, H, W).")
    to_pil = transforms.ToPILImage()
    pil_frames = [to_pil(frame) for frame in frames]
    if not pil_frames:
        return
    duration_ms = max(1, int(1000.0 / fps)) if fps > 0 else 250
    first, *rest = pil_frames
    first.save(
        path,
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=0,
    )


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint does not contain a resolved config dictionary.")

    model, flow_head, meta = build_models_from_config(config, device)
    model.load_state_dict(checkpoint["model"])
    flow_head.load_state_dict(checkpoint["flow_head"])

    if args.num_images is None:
        if args.labels:
            num_images = len(args.labels)
        else:
            num_images = 16
    else:
        num_images = args.num_images
    if num_images <= 0:
        raise ValueError("num-images must be positive.")

    labels = prepare_labels(
        args.labels,
        num_images,
        device,
        meta["n_classes"],
        meta.get("use_class_conditioning", True),
    )

    images, frame_stack = sample_images(
        model=model,
        flow_head=flow_head,
        num_images=num_images,
        labels=labels,
        num_patches=meta["num_patches"],
        dim_patch=meta["dim_patch"],
        img_channels=meta["img_channels"],
        patch_size=meta["patch_size"],
        cfg_scale=args.cfg_scale,
        use_class_conditioning=meta.get("use_class_conditioning", True),
        record_frames=args.save_video,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    nrow = args.nrow or max(1, int(math.sqrt(images.shape[0])))
    grid_path = output_dir / "grid.png"
    save_image(images, grid_path, nrow=nrow)

    for idx, img in enumerate(images):
        sample_path = output_dir / f"{args.prefix}_{idx:02d}.png"
        save_image(img.unsqueeze(0), sample_path)
        if args.save_video and frame_stack is not None:
            sample_frames = frame_stack[:, idx]
            video_path = sample_path.with_suffix(f".{args.video_format}")
            save_animation(sample_frames, video_path, fps=args.fps)

    print(f"Saved {images.shape[0]} samples to {output_dir}")
    print(f"Grid image written to {grid_path}")


if __name__ == "__main__":
    main()
