from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict


def _ensure_cfg(model_cfg: DictConfig | Dict[str, Any]) -> DictConfig:
    if isinstance(model_cfg, DictConfig):
        return model_cfg
    return OmegaConf.create(model_cfg)


def resolve_model_meta(model_cfg: DictConfig | Dict[str, Any]) -> Dict[str, Any]:
    cfg = _ensure_cfg(model_cfg)

    img_size = int(cfg.img_size)
    patch_size = int(cfg.patch_size)
    patch_area = patch_size * patch_size
    num_patches = (img_size // patch_size) ** 2

    img_chs = getattr(cfg, "img_chs", None)
    token_dim = getattr(cfg, "token_dim", None)
    inferred_dim_patch = None

    if img_chs is not None:
        inferred_dim_patch = patch_area * int(img_chs)
    if token_dim is not None:
        token_dim = int(token_dim)
        if inferred_dim_patch is None:
            inferred_dim_patch = token_dim
            if token_dim % patch_area != 0:
                raise ValueError("token_dim must be divisible by patch_size**2.")
            img_chs = token_dim // patch_area
        elif token_dim != inferred_dim_patch:
            raise ValueError(
                "token_dim disagrees with patch_size^2 * img_chs; please ensure the checkpoint config is consistent."
            )

    if inferred_dim_patch is None:
        raise ValueError("cfg.model must define either 'img_chs' or 'token_dim'.")
    dim_patch = int(inferred_dim_patch)
    if dim_patch % patch_area != 0:
        raise ValueError("Patch embedding dimension must be divisible by patch_size**2.")
    img_chs = int(img_chs)

    dim_latent = int(cfg.dim_latent)
    n_classes = int(cfg.n_classes)
    use_class_conditioning = bool(getattr(cfg, "use_class_conditioning", True))

    return {
        "img_size": img_size,
        "patch_size": patch_size,
        "img_channels": img_chs,
        "dim_latent": dim_latent,
        "dim_patch": dim_patch,
        "num_patches": num_patches,
        "n_classes": n_classes,
        "use_class_conditioning": use_class_conditioning,
    }


def inject_generator_defaults(model_cfg: DictConfig | Dict[str, Any]) -> Dict[str, Any]:
    cfg = _ensure_cfg(model_cfg)
    meta = resolve_model_meta(cfg)
    if "generator" in cfg:
        gen_cfg = cfg.generator
        # Some structured configs don't predeclare these fields. Temporarily
        # open the config so defaults can be injected safely.
        with open_dict(gen_cfg):
            gen_cfg.N_patches = meta["num_patches"]
            gen_cfg.dim_patch = meta["dim_patch"]
            gen_cfg.patch_size = meta["patch_size"]
            gen_cfg.dim_latent = meta["dim_latent"]
            gen_cfg.n_classes = meta["n_classes"]
            gen_cfg.use_class_conditioning = meta["use_class_conditioning"]
    return meta


def build_generator_from_cfg(
    model_cfg: DictConfig | Dict[str, Any],
    *,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    cfg = _ensure_cfg(model_cfg)
    meta = resolve_model_meta(cfg)

    generator_cfg = cfg.get("generator", None)
    if generator_cfg is not None:
        generator = instantiate(
            generator_cfg,
            N_patches=meta["num_patches"],
            dim_patch=meta["dim_patch"],
            patch_size=meta["patch_size"],
            n_classes=meta["n_classes"],
            dim_latent=meta["dim_latent"],
            use_class_conditioning=meta["use_class_conditioning"],
        ).to(device)
        return generator, meta

    # Fallback for legacy configs without a generator sub-config.
    from src.decoder_generator import (
        ArbitraryOrderDecoder,
        ArbitraryOrderGenerator,
        CausalSequenceDecoder,
        CausalSequenceGenerator,
    )

    generator_arch = str(getattr(cfg, "generator_arch", "arbitrary_order")).lower()
    if generator_arch in {"arbitrary_order", "arbitrary", "cross_attn"}:
        decoder = ArbitraryOrderDecoder(
            dim_latent=meta["dim_latent"],
            depth=int(cfg.get("decoder_depth", 4)),
            heads=int(cfg.get("decoder_num_heads", 8)),
            ff_mult=float(cfg.get("mlp_ratio", 4.0)),
            dropout=float(cfg.get("dropout", 0.0)),
            flash=bool(cfg.get("flash_attention", False)),
        )
        generator = ArbitraryOrderGenerator(
            decoder=decoder,
            N_patches=meta["num_patches"],
            patch_size=meta["patch_size"],
            n_classes=meta["n_classes"],
            dim_latent=meta["dim_latent"],
            dim_patch=meta["dim_patch"],
            positional_embedding=cfg.get("positional_embedding", "learned"),
            num_diffusion_steps=int(cfg.get("num_diffusion_steps", 10)),
            diffusion_depth=int(cfg.get("diffusion_depth", 4)),
            diffusion_width=int(cfg.get("diffusion_width", 128)),
            diffusion_batch_mul=int(cfg.get("diffusion_batch_mul", 4)),
            logit_sampling=cfg.get("logit_sampling", None),
            logit_sampling_enabled=bool(cfg.get("logit_sampling_enabled", False)),
            logit_sampling_mean=float(cfg.get("logit_sampling_mean", 0.0)),
            logit_sampling_std=float(cfg.get("logit_sampling_std", 1.0)),
            uncertainty_head=cfg.get("uncertainty_head", None),
            predict_uncertainty=bool(cfg.get("predict_uncertainty", False)),
            uncertainty_logvar_min=float(cfg.get("uncertainty_logvar_min", -7.0)),
            uncertainty_logvar_max=float(cfg.get("uncertainty_logvar_max", 7.0)),
            output_space=str(cfg.get("output_space", "v")),
            use_class_conditioning=meta["use_class_conditioning"],
            n_memory_buffer_tokens=int(cfg.get("n_memory_buffer_tokens", 0)),
            n_buffer_tokens=int(cfg.get("n_buffer_tokens", 0)),
        ).to(device)
    elif generator_arch in {"causal_sequence", "causal"}:
        decoder = CausalSequenceDecoder(
            dim_latent=meta["dim_latent"],
            depth=int(cfg.get("decoder_depth", 4)),
            heads=int(cfg.get("decoder_num_heads", 8)),
            ff_mult=float(cfg.get("mlp_ratio", 4.0)),
            dropout=float(cfg.get("dropout", 0.0)),
            flash=bool(cfg.get("flash_attention", False)),
            causal=False,
        )
        generator = CausalSequenceGenerator(
            decoder=decoder,
            N_patches=meta["num_patches"],
            patch_size=meta["patch_size"],
            n_classes=meta["n_classes"],
            dim_latent=meta["dim_latent"],
            dim_patch=meta["dim_patch"],
            positional_embedding=cfg.get("positional_embedding", "learned"),
            num_diffusion_steps=int(cfg.get("num_diffusion_steps", 10)),
            diffusion_depth=int(cfg.get("diffusion_depth", 4)),
            diffusion_width=int(cfg.get("diffusion_width", 128)),
            diffusion_batch_mul=int(cfg.get("diffusion_batch_mul", 4)),
            logit_sampling=cfg.get("logit_sampling", None),
            logit_sampling_enabled=bool(cfg.get("logit_sampling_enabled", False)),
            logit_sampling_mean=float(cfg.get("logit_sampling_mean", 0.0)),
            logit_sampling_std=float(cfg.get("logit_sampling_std", 1.0)),
            uncertainty_head=cfg.get("uncertainty_head", None),
            predict_uncertainty=bool(cfg.get("predict_uncertainty", False)),
            uncertainty_logvar_min=float(cfg.get("uncertainty_logvar_min", -7.0)),
            uncertainty_logvar_max=float(cfg.get("uncertainty_logvar_max", 7.0)),
            output_space=str(cfg.get("output_space", "v")),
            use_class_conditioning=meta["use_class_conditioning"],
            n_memory_buffer_tokens=int(cfg.get("n_memory_buffer_tokens", 0)),
            n_buffer_tokens=int(cfg.get("n_buffer_tokens", 0)),
        ).to(device)
    else:
        raise ValueError(
            f"Unsupported generator_arch '{generator_arch}'. "
            "Use 'arbitrary_order' or 'causal_sequence'."
        )

    return generator, meta
