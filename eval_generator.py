"""
Run generator evaluation against a checkpoint without performing further training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import hydra
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader

from pretrain_generator import (
    evaluate,
    init_distributed,
    log_eval_samples,
    make_amp_context,
    unwrap_model,
)
from src import mnist_sudoku_evaluation
from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator
from src.vae import AutoencoderKL


def _resolve_patch_dim(cfg: DictConfig) -> tuple[int, int, int]:
    img_size = cfg.model.img_size
    patch_size = cfg.model.patch_size
    patch_area = patch_size * patch_size
    cfg_dim_patch = getattr(cfg.model, "token_dim", None)
    img_channels = getattr(cfg.model, "img_chs", None)

    if img_channels is None and cfg_dim_patch is None:
        raise ValueError("cfg.model must define either 'img_chs' or 'token_dim'.")

    inferred_dim_patch: Optional[int] = None
    if img_channels is not None:
        inferred_dim_patch = patch_area * img_channels
    if cfg_dim_patch is not None:
        if inferred_dim_patch is None:
            inferred_dim_patch = cfg_dim_patch
        elif cfg_dim_patch != inferred_dim_patch:
            raise ValueError(
                "cfg.model.token_dim disagrees with patch_size^2 * img_chs. "
                "Please make them consistent."
            )

    if inferred_dim_patch is None:
        raise ValueError("Unable to infer patch embedding dimension.")

    if inferred_dim_patch % patch_area != 0:
        raise ValueError("Patch embedding dimension must be divisible by patch_size^2.")

    img_channels = inferred_dim_patch // patch_area
    return img_size, patch_size, img_channels


def _build_loader(
    *,
    dataset,
    loader_cfg,
    trainer_cfg: DictConfig,
    device: torch.device,
    default_shuffle: bool,
    default_drop_last: bool,
) -> DataLoader:
    cfg_dict = OmegaConf.to_container(loader_cfg, resolve=True) if loader_cfg is not None else {}
    batch_size = cfg_dict.pop("batch_size", trainer_cfg.batch_size)
    shuffle = cfg_dict.pop("shuffle", default_shuffle)
    drop_last = cfg_dict.pop("drop_last", default_drop_last)
    num_workers = cfg_dict.pop("num_workers", trainer_cfg.num_workers)
    pin_memory = cfg_dict.pop("pin_memory", device.type == "cuda")
    collate_cfg = cfg_dict.pop("collate_fn", None)
    if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
        collate_fn = instantiate(collate_cfg)
    else:
        collate_fn = collate_cfg
    if collate_fn is not None:
        cfg_dict["collate_fn"] = collate_fn
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **cfg_dict,
    )


def _load_checkpoint_weights(
    *,
    model: ArbitraryOrderGenerator,
    checkpoint_cfg: dict[str, Any] | None,
    use_ema: bool,
    strict: bool,
    device: torch.device,
) -> tuple[int, Path]:
    if checkpoint_cfg is None:
        raise ValueError("Evaluation requires trainer.checkpoint to be configured.")

    load_path = checkpoint_cfg.get("load_path")
    if not load_path:
        raise ValueError("Please provide trainer.checkpoint.load_path when running eval_generator.")

    ckpt_path = Path(str(load_path)).expanduser()
    if not ckpt_path.is_absolute():
        ckpt_path = Path(to_absolute_path(str(ckpt_path)))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file '{ckpt_path}' not found.")

    print(f"[Eval] Loading checkpoint from {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu")
    module_to_load = unwrap_model(model)
    model_state = payload.get("ema" if use_ema and payload.get("ema") is not None else "model")
    if model_state is None:
        raise KeyError("Checkpoint payload did not contain model or EMA weights.")

    # EMA wrapper stores weights inside the 'model' field.
    if isinstance(model_state, dict) and "model" in model_state:
        model_state = model_state["model"]

    module_to_load.load_state_dict(model_state, strict=strict)
    module_to_load.to(device)
    step = int(payload.get("step", 0))
    print(f"[Eval] Loaded weights from step {step} ({'EMA' if use_ema else 'model'}).")
    return step, ckpt_path


def _build_vae(cfg: DictConfig, device: torch.device) -> tuple[AutoencoderKL | None, float]:
    vae_cfg = getattr(cfg, "vae", None)
    if vae_cfg is None or not bool(getattr(vae_cfg, "enabled", False)):
        return None, 1.0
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
    scale_factor = float(
        getattr(vae, "scaling_factor", getattr(vae, "scale_factor", 1.0))
    )
    return vae, scale_factor


@hydra.main(config_path="config", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    distributed, rank, _world_size, local_rank = init_distributed()
    is_main_process = rank == 0

    if is_main_process:
        print(OmegaConf.to_yaml(cfg, resolve=True))

    requested_device = str(getattr(cfg, "device", getattr(cfg.run, "device", "cuda")))
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        if requested_device.startswith("cuda") and torch.cuda.is_available():
            device = torch.device(requested_device)
        else:
            device = torch.device("cpu")

    seed = getattr(getattr(cfg, "run", None), "seed", None)
    if seed is not None:
        torch.manual_seed(seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + rank)

    precision = str(getattr(cfg.trainer, "precision", "fp32")).lower()
    amp_context = make_amp_context(device, precision)

    img_size, patch_size, img_channels = _resolve_patch_dim(cfg)
    dim_patch = (patch_size * patch_size) * img_channels
    dim_latent = cfg.model.dim_latent
    num_patches = (img_size // patch_size) ** 2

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
        diffusion_width=cfg.model.diffusion_width,
        diffusion_batch_mul=cfg.model.diffusion_batch_mul,
        use_class_conditioning=bool(getattr(cfg.model, "use_class_conditioning", True)),
    ).to(device)
    model.eval()

    latent_mode = bool(getattr(cfg, "latent", False))
    online_encoding = bool(getattr(cfg.trainer, "online_encoding", False))
    if online_encoding and not latent_mode:
        raise ValueError("trainer.online_encoding=True requires cfg.latent=True.")

    vae, vae_scale_factor = _build_vae(cfg, device)
    if latent_mode and vae is None:
        raise ValueError("Latent mode enabled but no VAE configured.")

    eval_metrics_cfg = getattr(cfg.trainer, "eval_metrics", None)
    classifier_path = None
    if eval_metrics_cfg is not None:
        classifier_path = getattr(eval_metrics_cfg, "accuracy", None)
    sudoku_evaluator: mnist_sudoku_evaluation.MNISTSudokuEvaluation | None = None
    if classifier_path:
        resolved_classifier_path = to_absolute_path(str(classifier_path))
        sudoku_evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
            classifier_path=resolved_classifier_path,
            device=device,
        )

    val_dataset_cfg = OmegaConf.select(cfg.data, "val.dataset", default=None)
    if val_dataset_cfg is None:
        raise ValueError("cfg.data.val.dataset must be provided for evaluation.")
    val_dataset = instantiate(val_dataset_cfg)

    val_loader_cfg = OmegaConf.select(cfg.data, "val.loader", default=None)
    if val_loader_cfg is None:
        raise ValueError("cfg.data.val.loader must be provided for evaluation.")
    val_loader = _build_loader(
        dataset=val_dataset,
        loader_cfg=val_loader_cfg,
        trainer_cfg=cfg.trainer,
        device=device,
        default_shuffle=False,
        default_drop_last=False,
    )

    checkpoint_cfg = None
    if isinstance(cfg.trainer, DictConfig) and "checkpoint" in cfg.trainer:
        checkpoint_cfg = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)
        if checkpoint_cfg is not None:
            checkpoint_cfg = dict(checkpoint_cfg)

    eval_cfg = OmegaConf.select(cfg, "eval", default={}) or {}
    use_ema = bool(eval_cfg.get("use_ema", True))
    base_load_strict = True
    if checkpoint_cfg is not None:
        base_load_strict = bool(checkpoint_cfg.get("load_strict", True))
    load_strict = bool(eval_cfg.get("load_strict", base_load_strict))
    step, ckpt_path = _load_checkpoint_weights(
        model=model,
        checkpoint_cfg=checkpoint_cfg,
        use_ema=use_ema,
        strict=load_strict,
        device=device,
    )

    fid_reference_path = OmegaConf.select(cfg, "data.fid_dataset", default=None)
    metrics_cfg = {}
    if eval_metrics_cfg is not None:
        metrics_cfg = OmegaConf.to_container(eval_metrics_cfg, resolve=True) or {}
    metrics = evaluate(
        model=model,
        loader=val_loader,
        device=device,
        num_images=int(getattr(cfg.trainer, "num_fid_eval_images", 50000)),
        vae=vae,
        real_dataset_path=fid_reference_path,
        metrics=metrics_cfg,
        img_height=img_size,
        img_width=img_size,
        online_encoding=online_encoding,
        given_sudoku_numbers=getattr(cfg.data, "given_numbers", None),
    )

    if is_main_process:
        for name, value in metrics.items():
            if isinstance(value, dict):
                for sub_name, sub_value in value.items():
                    print(f"[Eval] {name}/{sub_name}: {sub_value:.6f}")
            else:
                print(f"[Eval] {name}: {value:.6f}")

    log_samples = bool(eval_cfg.get("log_samples", True))
    num_eval_images = int(eval_cfg.get("num_samples", getattr(cfg.trainer, "num_eval_samples", 4)))
    if log_samples and num_eval_images > 0:
        samples_dir = Path(cfg.run.output_dir) / "eval_samples"
        batch_for_logging: tuple[torch.Tensor, Optional[torch.Tensor]] | None = None
        try:
            batch_for_logging = next(iter(val_loader))
        except StopIteration:
            batch_for_logging = None

        if batch_for_logging is not None and online_encoding and latent_mode and vae is not None:
            images, labels = batch_for_logging
            images = images.to(device=device, dtype=next(model.parameters()).dtype)
            with torch.no_grad():
                images = vae.encode((images + 1) * 0.5).sample() * vae_scale_factor
            batch_for_logging = (images, labels)

        log_eval_samples(
            global_step=step,
            model=model,
            vae=vae,
            device=device,
            num_patches=num_patches,
            dim_patch=dim_patch,
            patch_size=patch_size,
            img_size=img_size,
            save_dir=samples_dir,
            num_images=num_eval_images,
            batch_size=4,
            batch=batch_for_logging,
            num_classes=model.n_classes,
            amp_context=amp_context,
            wandb_run=None,
            latent_mode=latent_mode,
            online_encoding=online_encoding,
            vae_scale_factor=vae_scale_factor,
            given_sudoku_numbers=40,
            log_attention_heatmaps=bool(eval_cfg.get("log_attention_heatmaps", False)),
            sudoku_evaluator=sudoku_evaluator,
        )
        if is_main_process:
            print(f"[Eval] Sample visualizations stored under {samples_dir}")

    if distributed and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
