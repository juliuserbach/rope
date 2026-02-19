"""
Generate images using a pretrained generator and a learned pointer policy.

This script mirrors ``generate_samples.py`` but uses the policy to pick the
next patch instead of drawing a random permutation. At each step the policy
chooses a patch index, the generator synthesises that patch, and the process
repeats until the image is complete.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torchvision import transforms
from torchvision.utils import save_image
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.policy import PointerPlanner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample images guided by a trained policy.")
    parser.add_argument(
        "--generator-checkpoint",
        type=Path,
        required=True,
        help="Path to the generator checkpoint produced by pretrain_generator.py.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        required=True,
        help="Path to the policy checkpoint produced by train_policy.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where generated samples will be written.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Number of images to generate. Defaults to len(labels) or 16 if labels not provided.",
    )
    parser.add_argument(
        "--labels",
        type=int,
        nargs="*",
        default=None,
        help="Optional class labels to condition on. If omitted, labels are drawn uniformly.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g. 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("sample", "greedy"),
        default="sample",
        help="How to choose actions from the policy distribution.",
    )
    parser.add_argument(
        "--save-grid",
        action="store_true",
        help="Save a single grid image instead of per-sample files.",
    )
    parser.add_argument(
        "--nrow",
        type=int,
        default=None,
        help="Number of images per row when saving a grid (defaults to sqrt(num-images)).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="policy_sample",
        help="Filename prefix for saved images.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save a per-sample patch rollout animation.",
    )
    parser.add_argument(
        "--video-format",
        type=str,
        default="gif",
        choices=("gif",),
        help="Video format for animations.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="Animation frame rate.",
    )
    return parser.parse_args()


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_generator(checkpoint_path: Path, device: torch.device):
    payload = torch.load(checkpoint_path, map_location=device)
    if "model" not in payload:
        raise ValueError("Generator checkpoint must include a 'model' state_dict.")
    config = payload.get("config")
    if config is None or "model" not in config:
        raise ValueError("Checkpoint config is missing a 'model' section.")

    model_cfg = dict(config["model"])
    img_size = int(model_cfg["img_size"])
    patch_size = int(model_cfg["patch_size"])
    img_chs = int(model_cfg["img_chs"])
    dim_latent = int(model_cfg["dim_latent"])
    dim_patch = patch_size * patch_size * img_chs
    num_patches = (img_size // patch_size) ** 2

    from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator

    decoder = ArbitraryOrderDecoder(
        dim_latent=dim_latent,
        depth=int(model_cfg.get("decoder_depth", 4)),
        heads=int(model_cfg.get("decoder_num_heads", 6)),
        ff_mult=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        flash=bool(model_cfg.get("flash_attention", True)),
    )
    use_class_conditioning = bool(model_cfg.get("use_class_conditioning", True))

    generator = ArbitraryOrderGenerator(
        decoder=decoder,
        N_patches=num_patches,
        patch_size=patch_size,
        n_classes=int(model_cfg["n_classes"]),
        dim_latent=dim_latent,
        dim_patch=dim_patch,
        positional_embedding=model_cfg.get("positional_embedding", "learned"),
        num_diffusion_steps=int(model_cfg.get("num_diffusion_steps", 10)),
        diffusion_depth=int(model_cfg.get("diffusion_depth", 3)),
        diffusion_width=int(model_cfg.get("diffusion_width", 128)),
        use_class_conditioning=use_class_conditioning,
    ).to(device)
    generator.load_state_dict(payload["model"])
    generator.eval()

    meta = {
        "img_size": img_size,
        "patch_size": patch_size,
        "img_chs": img_chs,
        "dim_latent": dim_latent,
        "dim_patch": dim_patch,
        "num_patches": num_patches,
        "n_classes": int(model_cfg["n_classes"]),
        "use_class_conditioning": use_class_conditioning,
    }
    return generator, meta


def load_policy(
    checkpoint_path: Path,
    device: torch.device,
    meta: Dict[str, int],
) -> torch.nn.Module:
    payload = torch.load(checkpoint_path, map_location=device)
    if "policy_state" not in payload:
        raise ValueError("Policy checkpoint must include 'policy_state'.")
    cfg_dict = payload.get("config")
    if cfg_dict is None or "policy" not in cfg_dict:
        raise ValueError("Policy checkpoint is missing the saved configuration.")

    policy_cfg = cfg_dict["policy"]
    policy_state = payload["policy_state"]
    cfg_obj = OmegaConf.create(policy_cfg)
    target = OmegaConf.select(cfg_obj, "_target_", default=None)
    if target:
        cfg_obj.N_patches = meta["num_patches"]
        cfg_obj.dim_patch = meta["dim_patch"]
        cfg_obj.n_classes = meta.get("n_classes", OmegaConf.select(cfg_obj, "n_classes", default=10))
        cfg_obj.use_class_conditioning = OmegaConf.select(
            cfg_obj,
            "use_class_conditioning",
            default=meta.get("use_class_conditioning", True),
        )
        policy = instantiate(cfg_obj).to(device)
    else:
        policy_cfg = dict(policy_cfg)
        policy_kwargs = {
            "pointer_d": policy_cfg.get("pointer_d", 256),
            "pointer_n_heads": policy_cfg.get("pointer_n_heads", 8),
            "pointer_ff_mult": policy_cfg.get("pointer_ff_mult", 4.0),
            "pointer_dropout": policy_cfg.get("pointer_dropout", 0.0),
            "pointer_flash": policy_cfg.get("pointer_flash", False),
            "positional_embedding": policy_cfg.get("positional_embedding", "learned"),
            "n_classes": policy_cfg.get("n_classes", meta["n_classes"]),
            "use_class_conditioning": policy_cfg.get(
                "use_class_conditioning",
                meta.get("use_class_conditioning", True),
            ),
        }

        policy = PointerPlanner(
            N_patches=meta["num_patches"],
            dim_patch=meta["dim_patch"],
            **policy_kwargs,
        ).to(device)
    policy.load_state_dict(policy_state)
    policy.eval()
    return policy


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
def sample_with_policy(
    generator,
    policy: torch.nn.Module,
    num_images: int,
    labels: Optional[Tensor],
    meta: Dict[str, int],
    sample_mode: str = "sample",
    record_frames: bool = False,
) -> Tuple[Tensor, Tensor | None]:
    use_class_conditioning = meta.get("use_class_conditioning", True)
    device = next(generator.parameters()).device
    if labels is not None:
        labels = labels.to(device=device, dtype=torch.long)
        batch_size = labels.shape[0]
    else:
        if use_class_conditioning:
            raise ValueError("Class-conditioned sampling requires labels, but none were provided.")
        batch_size = num_images
    num_patches = meta["num_patches"]
    dim_patch = meta["dim_patch"]
    patch_size = meta["patch_size"]
    img_chs = meta["img_chs"]
    dtype = next(generator.parameters()).dtype

    generator.eval()
    policy.eval()

    generator_cache = generator.init_kv_cache()
    policy_cache = policy.init_kv_cache()

    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)
    history_patches = torch.empty(batch_size, 0, dim_patch, device=device, dtype=dtype)
    history_latents = torch.empty(batch_size, 0, generator.dim_latent, device=device, dtype=dtype)
    history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=device)
    generated_patches = torch.zeros(batch_size, num_patches, dim_patch, device=device, dtype=dtype)
    frames: list[Tensor] | None = [] if record_frames else None

    for _step in range(num_patches):
        policy_mask = mask.clone()
        dist, _ = policy(
            history_patches,
            history_idx,
            policy_mask,
            labels,
            use_sparse_queries=True,
            cache=policy_cache,
        )
        if sample_mode == "greedy":
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()

        query_idx = action.unsqueeze(1)
        sampled_patch, sampled_patch_latent = generator.generate(
            history_latents,
            history_idx,
            query_idx=query_idx,
            condition=labels,
            cache=generator_cache,
        )

        batch_indices = torch.arange(batch_size, device=device)
        generated_patches[batch_indices, action] = sampled_patch.squeeze(1)
        history_patches = torch.cat([history_patches, sampled_patch], dim=1)
        history_latents = torch.cat([history_latents, sampled_patch_latent], dim=1)
        history_idx = torch.cat([history_idx, query_idx], dim=1)
        mask[batch_indices, action] = False
        if frames is not None:
            frame = unpatchify(generated_patches, patch_size, img_chs).clamp(0.0, 1.0)
            frames.append(frame.detach().cpu())

    images = unpatchify(generated_patches, patch_size, img_chs)
    images = images.clamp(0.0, 1.0)
    frame_stack = torch.stack(frames, dim=0) if frames is not None else None
    return images, frame_stack


def unpatchify(patches: Tensor, patch_size: int, channels: int) -> Tensor:
    bsz, num_patches, dim = patches.shape
    grid = int(math.isqrt(num_patches))
    if grid * grid != num_patches:
        raise ValueError("Number of patches must form a square grid.")
    if dim != patch_size * patch_size * channels:
        raise ValueError("Patch dimension mismatch.")

    patches = patches.view(bsz, grid, grid, patch_size, patch_size, channels)
    patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
    images = patches.view(bsz, channels, grid * patch_size, grid * patch_size)
    return images


def save_animation(frames: Tensor, path: Path, fps: float) -> None:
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
    set_seed(args.seed)

    requested_device = args.device
    device = torch.device(requested_device)
    if device.type.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = torch.device("cpu")

    generator, meta = load_generator(args.generator_checkpoint, device)
    policy = load_policy(args.policy_checkpoint, device, meta)

    num_images = args.num_images
    if num_images is None:
        num_images = len(args.labels) if args.labels else 16

    labels = prepare_labels(
        args.labels,
        num_images,
        device,
        meta["n_classes"],
        meta.get("use_class_conditioning", True),
    )

    images, frame_stack = sample_with_policy(
        generator=generator,
        policy=policy,
        num_images=num_images,
        labels=labels,
        meta=meta,
        sample_mode=args.sample_mode,
        record_frames=args.save_video,
    )

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.save_grid:
        nrow = args.nrow or int(math.ceil(math.sqrt(num_images)))
        grid_path = output_dir / f"{args.prefix}_grid.png"
        save_image(images, grid_path, nrow=nrow, normalize=True, value_range=(0, 1))

    for idx, img in enumerate(images):
        sample_path = output_dir / f"{args.prefix}_{idx:03d}.png"
        if not args.save_grid:
            save_image(img, sample_path, normalize=True, value_range=(0, 1))
        if args.save_video and frame_stack is not None:
            sample_frames = frame_stack[:, idx]
            video_path = sample_path.with_suffix(f".{args.video_format}")
            save_animation(sample_frames, video_path, fps=args.fps)

    print(f"Saved {num_images} images to {output_dir}")


if __name__ == "__main__":
    main()
