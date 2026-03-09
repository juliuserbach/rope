"""Generator pre-training implementation and trainer wrapper."""

from __future__ import annotations

import math
import os
import time
import traceback
import faulthandler
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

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
from .distributed import (
    init_distributed,
    reduce_tensor,
    average_gradients,
    unwrap_model,
    barrier_if_distributed,
)
from .checkpoint import CheckpointManager
from .dataloader import (
    build_loader_from_dataset,
    maybe_make_distributed_sampler,
)
from .amp import make_amp_context
from .wandb_setup import setup_wandb
from .ema_helpers import (
    select_model_for_eval,
    load_ema_state,
)
from .scheduling import (
    configure_scheduler,
    step_scheduler_on_step,
    step_scheduler_on_epoch,
)
from .param_scoping import (
    apply_generator_trainable_scope,
    collect_trainable_parameters,
    normalize_generator_trainable_scope,
)
from .base_trainer import BaseTrainer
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
from src.evaluation.generator_eval import (
    _encode_for_generator,
    evaluate,
    log_eval_samples,
    log_vae_reconstructions,
)
from src.evaluation.vae_eval import evaluate_vae_reconstruction

WandbRun = Any


def _run_generator_training(
    cfg: DictConfig,
    *,
    trainer: "GeneratorTrainer | None" = None,
) -> None:
    inject_generator_defaults(cfg.model)
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)

    checkpoint_cfg = None
    if isinstance(cfg.trainer, DictConfig) and "checkpoint" in cfg.trainer:
        checkpoint_cfg = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)
        if not checkpoint_cfg.get("enabled", True):
            checkpoint_cfg = None

    if trainer is None:
        dist_timeout_seconds = int(
            getattr(cfg.trainer, "distributed_timeout_seconds", 7200)
        )
        distributed, rank, world_size, local_rank = init_distributed(
            timeout_seconds=dist_timeout_seconds
        )
        is_main_process = rank == 0
        if is_main_process:
            print(OmegaConf.to_yaml(cfg, resolve=True))

        requested_device = str(getattr(cfg, "device", "cuda"))
        if distributed and torch.cuda.is_available():
            visible_cuda_devices = torch.cuda.device_count()
            local_cuda_index = local_rank % max(visible_cuda_devices, 1)
            torch.cuda.set_device(local_cuda_index)
            device = torch.device("cuda", local_cuda_index)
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
        if cfg.logging is not None:
            wandb_run = setup_wandb(
                cfg.logging,
                resolved_cfg,
                is_main_process=is_main_process,
            )
        else:
            wandb_run = None
        ckpt_manager = (
            CheckpointManager(checkpoint_cfg) if checkpoint_cfg is not None else None
        )
    else:
        (
            distributed,
            rank,
            world_size,
            local_rank,
            is_main_process,
            device,
        ) = trainer._runtime_values()
        amp_context = trainer.amp_context
        wandb_run = trainer.wandb_run
        ckpt_manager = (
            trainer.ckpt_manager
            if trainer.ckpt_manager is not None and trainer.ckpt_manager.enabled
            else None
        )
        seed = getattr(getattr(cfg, "run", None), "seed", None)
        if is_main_process:
            print(OmegaConf.to_yaml(cfg, resolve=True))

    local_cuda_index = local_rank
    if device.type == "cuda":
        local_cuda_index = (
            int(device.index) if device.index is not None else torch.cuda.current_device()
        )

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
    save_eval_samples_to_disk = bool(getattr(cfg.trainer, "save_eval_samples_to_disk", False))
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
    diagnostics_enabled = bool(getattr(cfg.trainer, "diagnostics_enabled", True))
    diagnostics_all_ranks = bool(getattr(cfg.trainer, "diagnostics_all_ranks", False))
    diagnostics_interval = int(getattr(cfg.trainer, "diagnostics_interval", 200))
    if diagnostics_interval <= 0:
        diagnostics_interval = 1
    # Disabled by default to avoid interrupting legitimately long eval stages
    # (e.g. distributed FID generation + metric computation).
    stall_trace_timeout_seconds = int(getattr(cfg.trainer, "stall_trace_timeout_seconds", 0))
    diag_state: dict[str, Any] = {"step": 0, "stage": "startup"}

    def diag_should_log(step: int, *, force: bool = False) -> bool:
        if not diagnostics_enabled:
            return False
        if not (is_main_process or diagnostics_all_ranks):
            return False
        return force or (step % diagnostics_interval == 0)

    def diag_log(message: str, *, step: Optional[int] = None, force: bool = False) -> None:
        actual_step = int(diag_state["step"] if step is None else step)
        if not diag_should_log(actual_step, force=force):
            return
        print(
            f"[Diag][rank={rank}][step={actual_step}][stage={diag_state['stage']}] {message}",
            flush=True,
        )

    def set_diag_stage(step: int, stage: str, *, force: bool = False) -> None:
        diag_state["step"] = int(step)
        diag_state["stage"] = stage
        diag_log(f"enter {stage}", step=step, force=force)
        if diagnostics_enabled and stall_trace_timeout_seconds > 0:
            try:
                faulthandler.cancel_dump_traceback_later()
                faulthandler.dump_traceback_later(stall_trace_timeout_seconds, repeat=False)
            except Exception:
                # Keep training even if fault handler scheduling is unavailable.
                pass

    def run_diag_stage(
        step: int,
        stage: str,
        fn: Callable[[], Any],
        *,
        force: bool = False,
    ) -> Any:
        set_diag_stage(step, stage, force=force)
        started = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:
            diag_log(f"{stage} failed with {exc.__class__.__name__}: {exc}", step=step, force=True)
            traceback.print_exc()
            raise
        elapsed = time.perf_counter() - started
        diag_log(f"{stage} finished in {elapsed:.2f}s", step=step, force=force or elapsed >= 10.0)
        return result

    loss_cfg_raw = OmegaConf.to_container(getattr(cfg.trainer, "loss", None), resolve=True)
    loss_cfg = dict(loss_cfg_raw) if isinstance(loss_cfg_raw, dict) else {}
    generator_training_objective = str(
        getattr(cfg.trainer, "generator_training_objective", "wrapper")
    ).strip().lower()
    if generator_training_objective not in {"wrapper", "mar_native"}:
        raise ValueError(
            "trainer.generator_training_objective must be one of: wrapper, mar_native"
        )
    if is_main_process:
        print(f"[Generator] training objective: {generator_training_objective}")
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
    generator_trainable_scope = normalize_generator_trainable_scope(
        getattr(cfg.trainer, "generator_trainable_scope", "all")
    )
    if mode_uses_generator:
        model, _ = build_generator_from_cfg(cfg.model, device=device)
        apply_generator_trainable_scope(model, scope=generator_trainable_scope)
        if is_main_process:
            print(f"[Params] Generator trainable scope: {generator_trainable_scope}")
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
            ddp_kwargs["device_ids"] = [int(local_cuda_index)]
            ddp_kwargs["output_device"] = int(local_cuda_index)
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
        set_diag_stage(step=0, stage="post_init_barrier", force=True)
        barrier_if_distributed(device)

    def build_loader(
        dataset,
        loader_cfg,
        *,
        default_shuffle: bool,
        default_drop_last: bool,
        sampler: Optional[torch.utils.data.Sampler] = None,
    ) -> DataLoader:
        return build_loader_from_dataset(
            dataset,
            loader_cfg,
            config_path="cfg.data.*.loader",
            default_batch_size=int(cfg.trainer.batch_size),
            default_shuffle=default_shuffle,
            default_drop_last=default_drop_last,
            default_num_workers=int(cfg.trainer.num_workers),
            default_pin_memory=(device.type == "cuda"),
            sampler=sampler,
        )

    train_loader_cfg = OmegaConf.select(cfg.data, "train.loader", default=None)
    train_sampler = maybe_make_distributed_sampler(
        train_dataset,
        distributed=distributed,
        split="train",
        world_size=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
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
            vae_eval_sampler = maybe_make_distributed_sampler(
                val_dataset,
                distributed=distributed,
                split="val",
                only_train_split=False,
                world_size=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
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
        trainable_generator_params = collect_trainable_parameters(model)
        if not trainable_generator_params:
            raise ValueError(
                "Generator training mode selected but no generator parameters are trainable. "
                "Check trainer.generator_trainable_scope."
            )
        optimizer_param_groups.append(
            {"params": trainable_generator_params, "lr": float(cfg.optim.lr)}
        )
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

    try:
        steps_per_epoch = len(train_loader)
    except TypeError:
        steps_per_epoch = None

    scheduler_cfg = getattr(cfg.optim, "scheduler", None)
    if scheduler_cfg is not None:
        warmup_epochs = OmegaConf.select(scheduler_cfg, "warmup_epochs", default=None)
        if warmup_epochs is not None:
            warmup_epochs_value = float(warmup_epochs)
            if warmup_epochs_value <= 0:
                raise ValueError("cfg.optim.scheduler.warmup_epochs must be > 0 when provided.")
            if steps_per_epoch is None:
                raise ValueError(
                    "cfg.optim.scheduler.warmup_epochs requires a dataloader with a defined length."
                )
            scheduler_interval_cfg = str(
                OmegaConf.select(scheduler_cfg, "interval", default="step")
            ).lower()
            if scheduler_interval_cfg != "step":
                raise ValueError(
                    "cfg.optim.scheduler.warmup_epochs currently requires cfg.optim.scheduler.interval='step'."
                )
            warmup_total_iters = max(1, int(math.ceil(warmup_epochs_value * float(steps_per_epoch))))
            scheduler_cfg_dict = OmegaConf.to_container(scheduler_cfg, resolve=True)
            if not isinstance(scheduler_cfg_dict, dict):
                raise TypeError("cfg.optim.scheduler must resolve to a mapping.")
            scheduler_cfg_dict.pop("warmup_epochs", None)
            scheduler_kwargs = scheduler_cfg_dict.setdefault("kwargs", {})
            if not isinstance(scheduler_kwargs, dict):
                raise TypeError("cfg.optim.scheduler.kwargs must resolve to a mapping when provided.")
            scheduler_kwargs["total_iters"] = warmup_total_iters
            scheduler_cfg = OmegaConf.create(scheduler_cfg_dict)
            if is_main_process:
                print(
                    f"[Scheduler] warmup_epochs={warmup_epochs_value:g} -> total_iters={warmup_total_iters} "
                    f"(steps_per_epoch={steps_per_epoch})."
                )

    scheduler, scheduler_interval, scheduler_monitor = configure_scheduler(
        optimizer, scheduler_cfg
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
            if not isinstance(checkpoint_payload, dict):
                checkpoint_payload = {"model": checkpoint_payload}

            if model is not None:
                module_to_load = unwrap_model(model)
                model_state = checkpoint_payload.get("model")
                if model_state is None:
                    model_state = checkpoint_payload.get("model_ema")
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
                try:
                    optimizer.load_state_dict(optimizer_state)
                except Exception as exc:
                    if is_main_process:
                        print(f"[Checkpoint] Skipping optimizer state load due to mismatch: {exc}")
            disc_optimizer_state = checkpoint_payload.get("optimizer_discriminator")
            if optimizer_discriminator is not None and disc_optimizer_state is not None:
                try:
                    optimizer_discriminator.load_state_dict(disc_optimizer_state)
                except Exception as exc:
                    if is_main_process:
                        print(
                            f"[Checkpoint] Skipping discriminator optimizer state load due to mismatch: {exc}"
                        )
            # set lr to cfg.optim.lr in case it differs from the checkpoint
            # for param_group in optimizer.param_groups:
            #     param_group["lr"] = cfg.optim.lr

            scheduler_state = checkpoint_payload.get("scheduler")
            if scheduler is not None and scheduler_state is not None:
                try:
                    scheduler.load_state_dict(scheduler_state)
                except Exception as exc:
                    if is_main_process:
                        print(f"[Checkpoint] Skipping scheduler state load due to mismatch: {exc}")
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


    def build_checkpoint_payload(step: int) -> dict[str, Any]:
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
        return checkpoint_payload

    def maybe_save_checkpoint(step: int, *, is_final: bool = False) -> None:
        if ckpt_manager is None or not ckpt_manager.enabled or not is_main_process:
            return
        payload_fn = lambda step=step: build_checkpoint_payload(step)
        if is_final:
            run_diag_stage(
                step,
                "checkpoint_save_final",
                lambda: ckpt_manager.save_final(
                    step,
                    payload_fn,
                    metrics={},
                    attach_metrics=False,
                ),
                force=True,
            )
            return
        run_diag_stage(
            step,
            "checkpoint_save_step",
            lambda: ckpt_manager.save_step(
                step,
                payload_fn,
                metrics={},
                attach_metrics=False,
            ),
        )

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
    if diagnostics_enabled and (is_main_process or diagnostics_all_ranks):
        print(
            "[Diag] diagnostics enabled "
            f"(interval={diagnostics_interval}, stall_trace_timeout_seconds={stall_trace_timeout_seconds}, "
            f"all_ranks={diagnostics_all_ranks}, log_interval={cfg.trainer.log_interval}, "
            f"log_img_interval={log_img_interval}, eval_interval={eval_interval})",
            flush=True,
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
        set_diag_stage(global_step, "train_step_start")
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

                use_mar_native_objective = (
                    generator_training_objective == "mar_native"
                    and hasattr(module_ref, "mar_forward_loss")
                )
                if use_mar_native_objective:
                    # Route native MAR objective through the wrapped model so DDP
                    # gradient synchronization hooks are active.
                    if model is None:
                        raise RuntimeError("Generator model is not initialized.")
                    empty_idx = torch.empty(
                        patch_tokens.shape[0], 0, device=device, dtype=torch.long
                    )
                    generator_loss = model(
                        history=patch_tokens,
                        history_idx=empty_idx,
                        query_idx=empty_idx,
                        condition=labels,
                        return_mar_forward_loss=True,
                        patch_tokens=patch_tokens,
                        deterministic_loss=False,
                    )
                else:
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
                "train/epoch": float(current_epoch + 1),
            }
            if steps_per_epoch is not None and steps_per_epoch > 0:
                epoch_progress = (
                    current_epoch
                    + (float((global_step - 1) % steps_per_epoch) + 1.0) / float(steps_per_epoch)
                )
                train_metrics["train/epoch_progress"] = float(epoch_progress)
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
                run_diag_stage(
                    global_step,
                    "wandb_log_train_metrics",
                    lambda: wandb_run.log(train_metrics, step=global_step),
                )

        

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
        if should_eval or should_log_images or should_log_vae_images:
            diag_log(
                "periodic hooks triggered "
                f"(should_eval={should_eval}, should_log_images={should_log_images}, "
                f"should_log_vae_images={should_log_vae_images})",
                step=global_step,
                force=True,
            )

        if (
            should_log_vae_images
            and is_main_process
            and phase_trains_vae
            and reconstructions is not None
        ):
            run_diag_stage(
                global_step,
                "log_vae_reconstructions",
                lambda: log_vae_reconstructions(
                    global_step=global_step,
                    originals=images,
                    reconstructions=reconstructions,
                    save_dir=samples_dir,
                    num_images=num_eval_images,
                    wandb_run=wandb_run,
                    save_to_disk=save_eval_samples_to_disk,
                ),
                force=True,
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
                metrics = run_diag_stage(
                    global_step,
                    "evaluate_generator_metrics",
                    lambda: evaluate(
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
                    ),
                    force=True,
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
                            run_diag_stage(
                                global_step,
                                "wandb_log_eval_fid",
                                lambda: wandb_run.log({"eval/FID": fid}, step=global_step),
                            )
                        if inception_score_mean is not None:
                            run_diag_stage(
                                global_step,
                                "wandb_log_eval_inception",
                                lambda: wandb_run.log(
                                    {
                                        "eval/Inception_Score": inception_score_mean,
                                        "eval/Inception_Score_Std": inception_score_std,
                                    },
                                    step=global_step,
                                ),
                            )
                        if accuracy is not None:
                            for difficulty, acc_value in accuracy.items():
                                run_diag_stage(
                                    global_step,
                                    f"wandb_log_eval_accuracy_{difficulty}",
                                    lambda difficulty=difficulty, acc_value=acc_value: wandb_run.log(
                                        {f"eval/Accuracy_{difficulty}": acc_value},
                                        step=global_step,
                                    ),
                                )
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
                        run_diag_stage(
                            global_step,
                            "log_eval_samples_during_eval",
                            lambda: log_eval_samples(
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
                                save_to_disk=save_eval_samples_to_disk,
                            ),
                            force=True,
                        )

            if phase_trains_vae and vae_eval_enabled:
                vae_eval_model = select_model_for_eval(vae, vae_ema_model)
                vae_metrics: dict[str, float] = {}
                if bool(eval_metrics.get("rfid", False)) and num_rfid_eval_images > 0:
                    rfid_metrics = run_diag_stage(
                        global_step,
                        "evaluate_vae_rfid",
                        lambda: evaluate_vae_reconstruction(
                            vae=vae_eval_model,
                            loader=vae_eval_loader,
                            device=device,
                            num_images=num_rfid_eval_images,
                            metrics={"rfid": True},
                            lpips_model=None,
                            fid_tmp_dir=cfg.trainer.get("fid_tmp_dir", None),
                            fid_cache_root=cfg.trainer.get("fid_cache_root", None),
                            fid_real_cache_name=cfg.trainer.get("fid_real_cache_name", None),
                            fid_samples_find_deep=bool(cfg.trainer.get("fid_samples_find_deep", False)),
                        ),
                        force=True,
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
                    psnr_lpips_metrics = run_diag_stage(
                        global_step,
                        "evaluate_vae_psnr_lpips",
                        lambda: evaluate_vae_reconstruction(
                            vae=vae_eval_model,
                            loader=vae_eval_loader,
                            device=device,
                            num_images=num_vae_eval_images,
                            metrics=quality_metrics,
                            lpips_model=vae_eval_lpips_model if quality_metrics["lpips"] else None,
                            fid_tmp_dir=cfg.trainer.get("fid_tmp_dir", None),
                            fid_cache_root=cfg.trainer.get("fid_cache_root", None),
                            fid_real_cache_name=cfg.trainer.get("fid_real_cache_name", None),
                            fid_samples_find_deep=bool(cfg.trainer.get("fid_samples_find_deep", False)),
                        ),
                        force=True,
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
                            run_diag_stage(
                                global_step,
                                "wandb_log_eval_vae_metrics",
                                lambda: wandb_run.log(to_log, step=global_step),
                            )

            if distributed:
                loss_tensor = torch.full((1,), float("nan"), device=device, dtype=torch.float32)
                if local_val_loss is not None and is_main_process:
                    loss_tensor.fill_(float(local_val_loss))
                run_diag_stage(
                    global_step,
                    "broadcast_eval_loss",
                    lambda: dist.broadcast(loss_tensor, src=0),
                    force=True,
                )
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
                run_diag_stage(
                    global_step,
                    "post_eval_barrier",
                    lambda: barrier_if_distributed(device),
                    force=True,
                )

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
                run_diag_stage(
                    global_step,
                    "log_eval_samples_periodic",
                    lambda: log_eval_samples(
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
                        save_to_disk=save_eval_samples_to_disk,
                    ),
                    force=True,
                )
        maybe_save_checkpoint(global_step)

        if is_main_process:
            progress.set_postfix(loss=f"{scalar_loss:.4f}")
        set_diag_stage(global_step, "train_step_end")
        if diagnostics_enabled and stall_trace_timeout_seconds > 0:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception:
                pass
    if checkpoint_cfg is not None and checkpoint_cfg.get("save_on_exit", False):
        maybe_save_checkpoint(last_step, is_final=True)

    if diagnostics_enabled and stall_trace_timeout_seconds > 0:
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:
            pass

    if trainer is None:
        if wandb_run is not None:
            wandb_run.finish()
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def run(cfg: DictConfig) -> None:
    """Compatibility shim used by legacy call-sites."""
    GeneratorTrainer(cfg).train()


class GeneratorTrainer(BaseTrainer):
    """Generator trainer using shared BaseTrainer lifecycle."""

    def __init__(
        self,
        cfg: DictConfig,
        *,
        train_fn: Optional[Callable[[DictConfig], None]] = None,
    ) -> None:
        super().__init__(cfg)
        self._train_fn = train_fn

    def _setup_components(self) -> None:
        # Existing training logic keeps component setup inside the train loop.
        return None

    def _runtime_values(
        self,
    ) -> tuple[bool, int, int, int, bool, torch.device]:
        return (
            self.state.distributed,
            self.state.rank,
            self.state.world_size,
            self.state.local_rank,
            self.state.is_main_process,
            self.state.device,
        )

    def _train_loop(self) -> None:
        if self._train_fn is not None:
            self._train_fn(self.cfg)
            return
        _run_generator_training(self.cfg, trainer=self)
