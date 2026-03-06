"""Policy training implementation and trainer wrapper."""

from __future__ import annotations

import time
import os
import math
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Optional, Callable

import matplotlib.pyplot as plt
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as torch_dist
from torchvision.utils import save_image
import wandb

from src.combined_generator import CombinedGenerator
from src.model_factory import build_generator_from_cfg, inject_generator_defaults, resolve_model_meta
from src.env import Environment
from src.policy import PointerPlanner
from src.visualization import save_attention_heatmap
from src.visualize_policy import (
    visualize_sudoku_policy_heatmap,
    visualize_sudoku_value_heatmap,
)
from src.logging_utils import log_gradients_to_wandb
from src.utils import get_vae_scale_factor
from src.vae import AutoencoderKL
from src import mnist_sudoku_evaluation
from src.grpo import (
    compute_group_advantages,
    compute_process_advantages,
    compute_signal_noise_diagnostics,
    collect_episode,
    grpo_update,
)
from src.generator_update import generator_update
from src.policy_visualization import (
    render_policy_rollout,
    save_animation,
    build_rollout_policy_sequence_artifacts,
)
from src.evaluation.policy_eval import (
    evaluate_policy_metrics,
    greedy_success_rate,
    _cohens_d,
    _compute_final_sudoku_l1,
)
from ema_pytorch import EMA
from .distributed import (
    init_distributed,
    unwrap_model,
    is_rank0,
)
from .amp import make_amp_context
from .wandb_setup import setup_wandb
from .ema_helpers import (
    select_model_for_eval,
    load_ema_state,
)
from .seed import set_seed
from .policy_dataloader import build_dataloader
from .checkpoint import (
    CheckpointManager,
    _normalize_metrics,
)
from .param_scoping import (
    apply_generator_trainable_scope,
    collect_trainable_parameters,
    normalize_generator_trainable_scope,
)
from .base_trainer import BaseTrainer
from src.patch_utils import sample_permutations

WandbRun = Any


def _normalize_given_ratio_sampling_mode(mode: Any) -> str:
    normalized = str(mode or "per_update").strip().lower()
    if normalized not in {"per_update", "per_group"}:
        raise ValueError(
            "env.given_ratio_sampling must be one of: 'per_update', 'per_group'."
        )
    return normalized


def _sample_given_ratio_for_update(
    given_ratio_cfg: Any,
    *,
    sampling_mode: str,
    base_batch_size: int,
    device: torch.device,
) -> float | Tensor:
    """
    Sample the given-ratio input for this update.

    Supported config forms:
      - `null`: uniform in [0, 1)
      - scalar: fixed ratio
      - [low, high]: uniform range
      - [v1, v2, ...]: discrete choices
    """

    def _sample_from_range(low: float, high: float) -> float | Tensor:
        low_f = float(low)
        high_f = float(high)
        if high_f < low_f:
            low_f, high_f = high_f, low_f
        if sampling_mode == "per_group":
            if low_f == high_f:
                return torch.full(
                    (base_batch_size,),
                    low_f,
                    device=device,
                    dtype=torch.float32,
                )
            return torch.empty(base_batch_size, device=device, dtype=torch.float32).uniform_(
                low_f, high_f
            )
        if low_f == high_f:
            return low_f
        return random.uniform(low_f, high_f)

    def _sample_from_values(values: list[float]) -> float | Tensor:
        if len(values) == 1:
            single = float(values[0])
            if sampling_mode == "per_group":
                return torch.full(
                    (base_batch_size,),
                    single,
                    device=device,
                    dtype=torch.float32,
                )
            return single
        if sampling_mode == "per_group":
            choices = torch.tensor(values, device=device, dtype=torch.float32)
            idx = torch.randint(
                low=0,
                high=len(values),
                size=(base_batch_size,),
                device=device,
            )
            return choices[idx]
        return float(random.choice(values))

    if given_ratio_cfg is None:
        if sampling_mode == "per_group":
            return torch.rand(base_batch_size, device=device, dtype=torch.float32)
        return random.random()

    if isinstance(given_ratio_cfg, (int, float)):
        return _sample_from_range(float(given_ratio_cfg), float(given_ratio_cfg))

    if isinstance(given_ratio_cfg, (list, tuple)):
        values = [float(v) for v in given_ratio_cfg]
        if len(values) == 0:
            raise ValueError("env.given_ratio list/tuple must not be empty.")
        if len(values) == 2:
            return _sample_from_range(values[0], values[1])
        return _sample_from_values(values)

    raise TypeError(
        "env.given_ratio must be null, a scalar, or a list/tuple of numeric values."
    )


def _ensure_policy_candidate_mask(mask: Tensor, done_mask: Optional[Tensor]) -> Tensor:
    """
    Keep planner input valid when some samples are already done.
    For done rows with no remaining candidates, expose a dummy candidate index 0.
    """
    mask_bool = mask.to(torch.bool)
    if done_mask is None:
        return mask_bool
    done_bool = done_mask.to(device=mask_bool.device, dtype=torch.bool)
    if not bool(done_bool.any()):
        return mask_bool
    no_actions = ~mask_bool.any(dim=1)
    force_rows = done_bool & no_actions
    if not bool(force_rows.any()):
        return mask_bool
    safe_mask = mask_bool.clone()
    safe_mask[force_rows, 0] = True
    return safe_mask


def _prefix_history_rows(history_mask: Optional[Tensor]) -> Optional[Tensor]:
    """
    Return per-row bool mask indicating whether valid entries are prefix-packed
    (no 0->1 transitions).
    """
    if history_mask is None:
        return None
    mask_bool = history_mask.to(torch.bool)
    if mask_bool.ndim != 2 or mask_bool.shape[1] <= 1:
        return torch.ones(mask_bool.shape[0], device=mask_bool.device, dtype=torch.bool)
    non_prefix = ((~mask_bool[:, :-1]) & mask_bool[:, 1:]).any(dim=1)
    return ~non_prefix


@contextmanager
def swap_env_generator(env: Environment, generator: nn.Module) -> Iterator[None]:
    original = env.generator
    env.generator = generator
    try:
        yield
    finally:
        env.generator = original


def load_pretrained_generator(
    checkpoint_path: Path,
    device: torch.device,
    freeze: bool,
    fallback_model_cfg: Optional[DictConfig] = None,
    state_dict_key: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any], Any]:
    payload = torch.load(checkpoint_path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError(
            "Checkpoint must be a dictionary payload."
        )

    config = payload.get("config")
    if config is not None and "model" in config:
        model_cfg = config["model"]
    elif fallback_model_cfg is not None:
        model_cfg = fallback_model_cfg
    else:
        raise ValueError(
            "Checkpoint config is missing the 'model' section required for reconstruction."
        )
    generator, _ = build_generator_from_cfg(model_cfg, device=device)

    selected_key = state_dict_key
    if selected_key is None:
        if "model" in payload:
            selected_key = "model"
        elif "model_ema" in payload:
            selected_key = "model_ema"
        else:
            raise ValueError("Checkpoint is missing generator weights ('model' or 'model_ema').")
    if selected_key not in payload:
        raise ValueError(
            f"Requested state_dict key '{selected_key}' is missing in checkpoint. "
            f"Available keys: {sorted(payload.keys())}"
        )
    generator.load_state_dict(payload[selected_key])
    ema_state = payload.get("ema")

    if freeze:
        generator.requires_grad_(False)
        generator.eval()

    return generator, model_cfg, ema_state


def _run_policy_training(
    cfg: DictConfig,
    *,
    trainer: "PolicyTrainer | None" = None,
) -> None:
    inject_generator_defaults(cfg.model)
    missing_generator_checkpoint = OmegaConf.is_missing(cfg, "generator_checkpoint")
    if missing_generator_checkpoint:
        print(OmegaConf.to_yaml(cfg, resolve=False))
    else:
        print(OmegaConf.to_yaml(cfg, resolve=True))

    generator_checkpoint = None
    if not missing_generator_checkpoint:
        generator_checkpoint = cfg.generator_checkpoint
        if isinstance(generator_checkpoint, str):
            if generator_checkpoint.strip() in {"", "???"}:
                generator_checkpoint = None

    if generator_checkpoint is None and bool(cfg.freeze_generator):
        raise ValueError(
            "Set `generator_checkpoint` to a pretrained checkpoint path "
            "or set freeze_generator=false to train from scratch."
        )
    generator_training_enabled = not bool(cfg.freeze_generator)
    generator_trainable_scope = normalize_generator_trainable_scope(
        getattr(cfg.trainer, "generator_trainable_scope", "all")
    )

    if trainer is None:
        dist_timeout_seconds = int(getattr(cfg.trainer, "distributed_timeout_seconds", 7200))
        distributed, rank, world_size, local_rank = init_distributed(
            timeout_seconds=dist_timeout_seconds
        )
        device_str = cfg.run.device
        if cfg.run.device.startswith("cuda") and not torch.cuda.is_available():
            device_str = "cpu"
        if distributed and device_str.startswith("cuda"):
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device(device_str)
        set_seed(int(cfg.run.seed) + rank)
    else:
        distributed, rank, world_size, local_rank, device = trainer._runtime_values()

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    default_precision = str(getattr(cfg.trainer, "precision", "fp32")).lower()
    policy_precision = str(
        getattr(cfg.trainer, "policy_precision", default_precision)
    ).lower()
    generator_precision = str(
        getattr(cfg.trainer, "generator_precision", default_precision)
    ).lower()
    policy_amp_context = make_amp_context(device, policy_precision)
    generator_amp_context = make_amp_context(device, generator_precision)
    if is_rank0(rank):
        print(
            f"[Precision] policy={policy_precision}, generator={generator_precision} "
            f"(default={default_precision}) on device={device.type}."
        )

    generator_ema_state = None
    if generator_checkpoint is None:
        if is_rank0(rank):
            print(
                "[Warning] generator_checkpoint is not set; initializing the "
                "generator from config and training from scratch."
            )
        generator, generator_meta = build_generator_from_cfg(cfg.model, device=device)
    else:
        checkpoint_path = Path(to_absolute_path(str(generator_checkpoint)))
        state_dict_key = OmegaConf.select(
            cfg, "generator_checkpoint_state_key", default=None
        )
        generator, generator_cfg, generator_ema_state = load_pretrained_generator(
            checkpoint_path,
            device=device,
            freeze=bool(cfg.freeze_generator),
            fallback_model_cfg=cfg.model,
            state_dict_key=state_dict_key,
        )
        generator_meta = resolve_model_meta(generator_cfg)
    # overwrite diffusion_batch_mul
    if hasattr(cfg.model, "generator"):
        generator.diffusion_batch_mul = cfg.model.generator.diffusion_batch_mul
    else:
        generator.diffusion_batch_mul = cfg.model.diffusion_batch_mul
    if generator_training_enabled:
        apply_generator_trainable_scope(generator, scope=generator_trainable_scope)
        generator.train()
        if is_rank0(rank):
            print(f"[Params] Generator trainable scope: {generator_trainable_scope}")
    generator_base = generator
    ema_decay = float(getattr(cfg.trainer, "ema_decay", 0.0))
    ema_model: EMA | None = None
    if ema_decay > 0.0:
        ema_model = EMA(
            generator_base,
            beta=ema_decay,
            update_after_step=100,
            update_every=1,
            include_online_model=False,
        )
        ema_model.ema_model.eval()
        if generator_ema_state is not None:
            load_ema_state(ema_model, generator_ema_state)
    if bool(cfg.trainer.get("compile_generator", False)):
        if hasattr(torch, "compile"):
            try:
                generator = torch.compile(generator, dynamic=True)
            except TypeError:
                generator = torch.compile(generator)
        else:
            print(
                "[Warning] torch.compile is unavailable; skipping generator compilation."
            )

    image_size = int(generator_meta["img_size"])
    patch_size = int(generator_meta["patch_size"])
    img_chs = int(generator_meta["img_channels"])
    num_patches = int(generator_meta["num_patches"])
    dim_patch = int(generator_meta["dim_patch"])
    n_classes = int(generator_meta["n_classes"])
    use_class_conditioning = bool(generator_meta["use_class_conditioning"])

    grid_side = int(math.isqrt(num_patches))
    log_attention_heatmaps = bool(cfg.trainer.log_attention_heatmaps)
    log_policy_heatmaps = bool(cfg.trainer.get("log_policy_heatmaps", False))
    log_generator_logprob_heatmaps = bool(
        cfg.trainer.get("log_generator_logprob_heatmaps", False)
    )
    policy_viz_interval = int(cfg.trainer.get("policy_viz_interval", 500))
    latent_mode = bool(cfg.env.latent)
    online_encoding = bool(cfg.trainer.online_encoding)

    dataloader = build_dataloader(
        cfg.data,
        image_size=image_size,
        img_channels=img_chs,
        batch_size=int(cfg.trainer.batch_size),
        num_workers=int(cfg.dataloader.num_workers),
        distributed=distributed,
        rank=rank,
        world_size=world_size,
    )
    policy_batch_size = int(cfg.trainer.batch_size)
    generator_batch_size = int(
        cfg.trainer.get("generator_batch_size", int(cfg.trainer.batch_size))
    )
    if not generator_training_enabled:
        generator_batch_size = policy_batch_size
    generator_dataloader = dataloader
    if generator_training_enabled and generator_batch_size != policy_batch_size:
        generator_dataloader = build_dataloader(
            cfg.data,
            image_size=image_size,
            img_channels=img_chs,
            batch_size=generator_batch_size,
            num_workers=int(cfg.dataloader.num_workers),
            distributed=distributed,
            rank=rank,
            world_size=world_size,
        )
    given_sudoku_numbers_cfg = getattr(cfg.data, "given_numbers", None)
    if OmegaConf.is_config(given_sudoku_numbers_cfg):
        given_sudoku_numbers = OmegaConf.to_object(given_sudoku_numbers_cfg)
    else:
        given_sudoku_numbers = given_sudoku_numbers_cfg
    qual_data_iter: Optional[Iterator[Any]] = None
    eval_metrics_cfg = cfg.trainer.eval_metrics
    eval_metrics: Dict[str, Any] = {}
    if eval_metrics_cfg is not None:
        metrics_dict = OmegaConf.to_container(eval_metrics_cfg, resolve=True)
        if isinstance(metrics_dict, dict):
            eval_metrics = metrics_dict
    eval_batch_size = int(
        getattr(cfg.trainer, "eval_batch_size", cfg.trainer.batch_size)
    )
    eval_loader: Optional[DataLoader] = None
    if eval_metrics.get("accuracy"):
        overfit_cfg = OmegaConf.select(cfg.data, "overfit", default=None)
        overfit_enabled = bool(
            overfit_cfg is not None and bool(getattr(overfit_cfg, "enabled", False))
        )
        accuracy_eval_split = "train" if overfit_enabled else "val"
        if overfit_enabled:
            print(
                "[Eval] Overfit mode enabled; using training split for accuracy evaluation."
            )
        try:
            eval_loader = build_dataloader(
                cfg.data,
                image_size=image_size,
                img_channels=img_chs,
                batch_size=eval_batch_size,
                loader_batch_size_override=eval_batch_size,
                num_workers=int(cfg.dataloader.num_workers),
                split=accuracy_eval_split,
                distributed=False,
            )
        except Exception as exc:  # pragma: no cover - fallback is informational
            print(f"[Eval] Failed to build validation dataloader: {exc}")
            eval_loader = None

    def next_qual_batch(num_items: int) -> Tuple[Tensor, Optional[Tensor]]:
        nonlocal qual_data_iter
        if qual_data_iter is None:
            qual_data_iter = iter(dataloader)
        try:
            batch = next(qual_data_iter)
        except StopIteration:
            qual_data_iter = iter(dataloader)
            batch = next(qual_data_iter)
        images, cond = batch
        images = images[:num_items].clone()
        if cond is not None and hasattr(cond, "clone"):
            cond = cond[:num_items].clone()
        return images, cond

    def next_givens_batch(num_items: int) -> Optional[Tuple[Tensor, Optional[Tensor]]]:
        if given_sudoku_numbers is None:
            return None
        return next_qual_batch(num_items)

    def next_qual_labels(num_items: int) -> Optional[Tensor]:
        _, cond = next_qual_batch(num_items)
        if cond is None or not torch.is_tensor(cond):
            return None
        return cond.to(dtype=torch.long).cpu()

    vae_cfg = cfg.vae
    vae = None
    vae_scale_factor = 1.0
    if vae_cfg.enabled:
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
        vae_scale_factor = get_vae_scale_factor(vae, default=1.0)
    # Pass the Hydra environment config directly to Environment. This keeps
    # the original config structure (with OmegaConf features) and avoids
    # constructing an ad-hoc SimpleNamespace which caused confusion.
    # If Environment needs explicit overrides, pass them as separate kwargs.
    env_config = cfg.env
    env = Environment(
        generator=generator,
        dataloader=dataloader,
        vae=vae,
        config=env_config,
        device=device,
        patch_size=patch_size,
        image_size=image_size,
        online_encode=online_encoding,
    )
    generator_env = env
    if generator_training_enabled and generator_dataloader is not dataloader:
        generator_env = Environment(
            generator=generator,
            dataloader=generator_dataloader,
            vae=vae,
            config=env_config,
            device=device,
            patch_size=patch_size,
            image_size=image_size,
            online_encode=online_encoding,
        )
    prefill_mode = getattr(env, "prefill_mode", "sudoku")
    given_ratio_cfg = OmegaConf.select(cfg, "env.given_ratio", default=None)
    if given_ratio_cfg is not None and OmegaConf.is_config(given_ratio_cfg):
        given_ratio_cfg = OmegaConf.to_object(given_ratio_cfg)
    given_ratio_sampling = _normalize_given_ratio_sampling_mode(
        getattr(cfg.env, "given_ratio_sampling", "per_update")
    )

    policy_target = str(getattr(cfg.policy, "_target_", ""))
    if policy_target.endswith("GreedySudokuPlanner"):
        from src.greedy_sudoku_policy import GreedySudokuPlanner

        needs_vae = bool(getattr(cfg.env, "latent", False))
        if needs_vae and vae is None:
            raise ValueError(
                "GreedySudokuPlanner requires a VAE when running in latent mode."
            )
        policy = GreedySudokuPlanner(
            classifier_path=str(cfg.env.classifier_path),
            device=device,
            patch_size=patch_size,
            grid_size=int(round(math.sqrt(num_patches))),
            vae=vae if needs_vae else None,
        ).to(device)
    elif policy_target.endswith("GeneratorLogProbPlanner"):
        policy = instantiate(
            cfg.policy,
            generator=generator,
            N_patches=num_patches,
            dim_patch=dim_patch,
            n_classes=n_classes,
            use_class_conditioning=use_class_conditioning,
        ).to(device)
    else:
        policy = instantiate(
            cfg.policy,
            N_patches=num_patches,
            dim_patch=dim_patch,
            n_classes=n_classes,
            use_class_conditioning=use_class_conditioning,
        ).to(device)

    if bool(cfg.trainer.compile_policy):
        if hasattr(torch, "compile"):
            try:
                policy = torch.compile(policy, dynamic=True)
            except TypeError:
                policy = torch.compile(policy)
        else:
            print(
                "[Warning] torch.compile is unavailable; skipping policy compilation."
            )

    if distributed:
        policy = torch.nn.parallel.DistributedDataParallel(
            policy, device_ids=[local_rank] if device.type == "cuda" else None
        )
        if generator_training_enabled:
            generator = torch.nn.parallel.DistributedDataParallel(
                generator, device_ids=[local_rank] if device.type == "cuda" else None
            )

    optimiser = torch.optim.Adam(policy.parameters(), lr=float(cfg.grpo.lr))
    if generator_training_enabled:
        trainable_generator_params = collect_trainable_parameters(generator)
        if not trainable_generator_params:
            raise ValueError(
                "Generator training enabled but no generator parameters are trainable. "
                "Check trainer.generator_trainable_scope."
            )
        optimiser_generator = torch.optim.AdamW(
            trainable_generator_params,
            lr=float(cfg.optim.lr),
            weight_decay=float(cfg.optim.weight_decay),
            betas=cfg.optim.betas,
        )
    else:
        optimiser_generator = None
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    if trainer is None:
        wandb_run = setup_wandb(cfg.logging, resolved_cfg, is_main_process=is_rank0(rank))
    else:
        wandb_run = trainer.wandb_run
    checkpoint_cfg = cfg.trainer.checkpoint
    if trainer is None:
        ckpt_manager = CheckpointManager(checkpoint_cfg)
    else:
        ckpt_manager = trainer.ckpt_manager

    def build_payload(step: int) -> Dict[str, Any]:
        payload = {
            "step": step,
            "policy_state": (
                policy.module if hasattr(policy, "module") else policy
            ).state_dict(),
            "optim_state": optimiser.state_dict(),
            "config": resolved_cfg,
        }
        if optimiser_generator is not None:
            payload["generator_state"] = (
                generator.module if hasattr(generator, "module") else generator
            ).state_dict()
            payload["optim_state_generator"] = optimiser_generator.state_dict()
        if ema_model is not None:
            payload["ema"] = ema_model.state_dict()
        return payload

    last_metrics: Dict[str, Any] = {}
    last_step = 0
    resume_step = 0
    load_path_cfg = checkpoint_cfg.get("load_path") if checkpoint_cfg else None
    load_strict = (
        bool(checkpoint_cfg.get("load_strict", True)) if checkpoint_cfg else True
    )
    if load_path_cfg:
        load_path = Path(to_absolute_path(str(load_path_cfg))).expanduser()
        if load_path.is_file():
            payload = torch.load(load_path, map_location=device)
            if "policy_state" not in payload:
                raise ValueError(
                    f"Checkpoint at {load_path} is missing 'policy_state'."
                )
            target_policy = policy.module if hasattr(policy, "module") else policy
            target_policy.load_state_dict(payload["policy_state"], strict=load_strict)

            optim_state = payload.get("optim_state")
            if optim_state:
                try:
                    optimiser.load_state_dict(optim_state)
                except Exception as exc:  # pragma: no cover - warn only
                    print(f"[Checkpoint] Failed to load policy optimiser state: {exc}")

            if generator_training_enabled:
                if "generator_state" in payload:
                    target_generator = (
                        generator.module if hasattr(generator, "module") else generator
                    )
                    target_generator.load_state_dict(
                        payload["generator_state"], strict=load_strict
                    )
                if (
                    optimiser_generator is not None
                    and "optim_state_generator" in payload
                ):
                    try:
                        optimiser_generator.load_state_dict(
                            payload["optim_state_generator"]
                        )
                    except Exception as exc:  # pragma: no cover - warn only
                        print(
                            f"[Checkpoint] Failed to load generator optimiser state: {exc}"
                        )
            ema_state = payload.get("ema")
            if ema_model is not None and ema_state is not None:
                load_ema_state(ema_model, ema_state)

            resume_step = int(payload.get("step", 0))
            last_metrics = payload.get("metrics", {}) or {}
            last_step = resume_step
            print(
                f"[Checkpoint] Resumed training from {load_path} at step {resume_step}."
            )
        else:
            print(f"[Checkpoint] Specified load_path does not exist: {load_path}")

    total_updates = int(cfg.grpo.total_updates)
    start_update = resume_step + 1
    eval_only = bool(getattr(cfg.trainer, "eval_only", False))
    if start_update > total_updates and not eval_only:
        print(
            f"[Checkpoint] Resume step {resume_step} exceeds total_updates {total_updates}; nothing to do."
        )
        return

    log_interval = max(1, int(cfg.grpo.log_interval))
    eval_interval_cfg = int(cfg.trainer.eval_interval)
    eval_interval = max(1, eval_interval_cfg) if eval_interval_cfg > 0 else 0
    if not eval_metrics:
        eval_interval = 0
    fid_distributed_eval = bool(getattr(cfg.trainer, "fid_distributed", False))
    wants_fid_eval = bool(eval_metrics.get("fid")) or bool(
        eval_metrics.get("inception_score")
    )
    run_eval_all_ranks = bool(distributed and fid_distributed_eval and wants_fid_eval)
    eval_sample_mode = str(getattr(cfg.trainer, "eval_sample_mode", "greedy"))
    eval_num_images = int(cfg.trainer.num_fid_eval_images)
    real_dataset_path = getattr(cfg.trainer, "real_dataset_path", None)

    qual_cfg = cfg.qualitative
    qual_enabled = bool(qual_cfg and qual_cfg.get("enabled", True))
    qual_sudoku_evaluator: Optional[Any] = None
    if qual_enabled:
        qual_interval = max(1, int(qual_cfg.get("interval", log_interval)))
        qual_num = max(1, int(qual_cfg.get("num_samples", 1)))
        qual_mode = str(qual_cfg.get("sample_mode", "greedy"))
        qual_fps = float(qual_cfg.get("fps", 4.0))
        qual_log_policy_sequence = bool(qual_cfg.get("log_policy_sequence", False))
        qual_log_policy_sequence_table = bool(
            qual_cfg.get("log_policy_sequence_table", True)
        )
        qual_policy_sequence_max_steps = max(
            0, int(qual_cfg.get("policy_sequence_max_steps", 0))
        )
        qual_highlight_rule_violations = bool(
            qual_cfg.get("highlight_rule_violations", True)
        )
        qual_dir = Path(
            to_absolute_path(
                str(qual_cfg.get("dir", Path(cfg.run.output_dir) / "qualitative"))
            )
        )
        qual_dir.mkdir(parents=True, exist_ok=True)
        if qual_highlight_rule_violations:
            classifier_path = getattr(cfg.env, "classifier_path", None)
            if classifier_path:
                try:
                    qual_sudoku_evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
                        str(classifier_path),
                        device=device,
                    )
                except Exception as exc:
                    print(
                        "[Qualitative] Failed to initialize Sudoku evaluator for rule "
                        f"highlights: {exc}"
                    )
                    qual_sudoku_evaluator = None
    else:
        qual_interval = 0
        qual_num = 0
        qual_mode = "greedy"
        qual_fps = 4.0
        qual_log_policy_sequence = False
        qual_log_policy_sequence_table = False
        qual_policy_sequence_max_steps = 0
        qual_highlight_rule_violations = False
        qual_dir = None

    policy_mod = policy.module if hasattr(policy, "module") else policy
    generator_mod = generator.module if hasattr(generator, "module") else generator
    qual_needs_class_labels = bool(
        getattr(policy_mod, "use_class_conditioning", False)
        or getattr(generator_mod, "use_class_conditioning", False)
    )

    def _normalize_render_labels(labels: Tensor, *, num_items: int) -> Optional[Tensor]:
        if labels.numel() == 0:
            return None
        labels = labels.to(dtype=torch.long).reshape(-1)
        if labels.shape[0] < num_items:
            repeats = math.ceil(num_items / max(labels.shape[0], 1))
            labels = labels.repeat(repeats)
        return labels[:num_items].cpu()

    def _resolve_qual_labels(
        *,
        update_idx: int,
        render_conditions: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        if render_conditions is not None and torch.is_tensor(render_conditions):
            labels = _normalize_render_labels(
                render_conditions.detach().cpu(),
                num_items=qual_num,
            )
            if labels is not None:
                return labels
        if not qual_needs_class_labels:
            return torch.zeros(qual_num, dtype=torch.long)
        labels = next_qual_labels(qual_num)
        if labels is not None:
            normalized = _normalize_render_labels(labels, num_items=qual_num)
            if normalized is not None:
                return normalized
        print(
            f"[Qualitative] Skipping rollout at update {update_idx}: class-conditioned model has no labels."
        )
        return None

    def _log_qualitative_rollout(
        *,
        update_idx: int,
        rollout_generator: nn.Module,
        render_labels: Tensor,
    ) -> None:
        if not qual_enabled or qual_dir is None or not is_rank0(rank):
            return
        images_render, frame_stack, attention_records, rollout_viz = render_policy_rollout(
            policy,
            rollout_generator,
            render_labels,
            sample_mode=qual_mode,
            log_attention=log_attention_heatmaps,
            latent=latent_mode,
            vae=vae,
            vae_scale_factor=vae_scale_factor,
            online_encoding=online_encoding,
            given_sudoku_numbers=0,
            givens_batch=next_givens_batch(qual_num),
        )
        if frame_stack is None:
            return

        policy_sequence_logged = False
        for sample_idx in range(min(qual_num, frame_stack.shape[1])):
            frames = frame_stack[:, sample_idx]
            gif_path = qual_dir / f"update_{update_idx:05d}_sample_{sample_idx:02d}.gif"
            save_animation(frames, gif_path, qual_fps)
            if wandb_run is not None and sample_idx == 0:
                wandb_run.log(
                    {"qualitative/animation": wandb.Video(str(gif_path), format="gif")},
                    step=update_idx,
                )
            if (
                not policy_sequence_logged
                and qual_log_policy_sequence
                and rollout_viz is not None
                and sample_idx == 0
            ):
                try:
                    sequence_frames, sequence_table = (
                        build_rollout_policy_sequence_artifacts(
                            rollout_viz,
                            sample_idx=sample_idx,
                            grid_side=grid_side,
                            max_steps=qual_policy_sequence_max_steps,
                            include_table=qual_log_policy_sequence_table,
                            sudoku_evaluator=qual_sudoku_evaluator,
                            highlight_rule_violations=qual_highlight_rule_violations,
                        )
                    )
                    if sequence_frames is not None:
                        sequence_path = (
                            qual_dir
                            / f"update_{update_idx:05d}_sample_{sample_idx:02d}_policy_rollout.gif"
                        )
                        save_animation(sequence_frames, sequence_path, qual_fps)
                        if wandb_run is not None:
                            wandb_payload: Dict[str, Any] = {
                                "qualitative/policy_rollout_sequence": wandb.Video(
                                    str(sequence_path),
                                    format="gif",
                                )
                            }
                            if sequence_table is not None:
                                wandb_payload["qualitative/policy_rollout_steps"] = (
                                    sequence_table
                                )
                            wandb_run.log(
                                wandb_payload,
                                step=update_idx,
                            )
                except Exception as exc:
                    print(
                        "[Qualitative] Failed to build policy rollout sequence "
                        f"at update {update_idx}: {exc}"
                    )
                finally:
                    policy_sequence_logged = True

        png_path = qual_dir / f"update_{update_idx:05d}_grid.png"
        save_image(
            images_render,
            png_path,
            nrow=min(images_render.shape[0], qual_num),
            normalize=True,
            value_range=(0, 1),
        )
        if wandb_run is not None:
            wandb_run.log(
                {"qualitative/grid": wandb.Image(str(png_path))},
                step=update_idx,
            )
        if log_attention_heatmaps and attention_records:
            attn_dir = qual_dir / "attention" / f"update_{update_idx:05d}"
            attn_dir.mkdir(parents=True, exist_ok=True)
            for source, record in attention_records.items():
                heatmaps = record.get("heatmaps") or []
                query_indices = record.get("query_indices")
                valid_mask = record.get("valid_mask", None)
                title_prefix = record.get("title_prefix", source.title())
                max_samples = min(len(heatmaps), qual_num)
                for sample_idx in range(max_samples):
                    if valid_mask is not None and sample_idx < len(valid_mask):
                        if not bool(valid_mask[sample_idx].item()):
                            continue
                    heatmap = heatmaps[sample_idx]
                    query_idx_val = None
                    if query_indices is not None and sample_idx < len(query_indices):
                        query_idx_val = int(query_indices[sample_idx].item())
                    rowinfo = ""
                    if query_idx_val is not None:
                        row = query_idx_val // grid_side
                        col = query_idx_val % grid_side
                        rowinfo = f" | patch {query_idx_val} ({row}, {col})"
                    title = f"{title_prefix} | sample {sample_idx:02d}{rowinfo}"
                    heatmap_path = attn_dir / f"{source}_sample_{sample_idx:02d}.png"
                    save_attention_heatmap(
                        heatmap,
                        heatmap_path,
                        title,
                        grid_side=grid_side,
                        query_idx=query_idx_val,
                    )
                    if wandb_run is not None and sample_idx == 0:
                        wandb_run.log(
                            {
                                f"attention/{source}": wandb.Image(
                                    str(heatmap_path), caption=title
                                )
                            },
                            step=update_idx,
                        )

    if eval_only:
        eval_results: Dict[str, float] = {}
        eval_generator: Optional[nn.Module] = None

        def _get_eval_generator() -> nn.Module:
            nonlocal eval_generator
            if eval_generator is None:
                eval_generator = select_model_for_eval(generator_base, ema_model)
            return eval_generator

        if eval_metrics:
            should_run_eval = run_eval_all_ranks or is_rank0(rank)
            if should_run_eval:
                eval_results = evaluate_policy_metrics(
                    unwrap_model(policy),
                    _get_eval_generator(),
                    eval_loader=eval_loader,
                    metrics_cfg=eval_metrics,
                    device=device,
                    num_eval_images=eval_num_images,
                    sample_batch_size=eval_batch_size,
                    vae=vae,
                    vae_scale_factor=vae_scale_factor,
                    sample_mode=eval_sample_mode,
                    real_dataset_path=real_dataset_path,
                    fid_tmp_dir=getattr(cfg.trainer, "fid_tmp_dir", None),
                    fid_cache_root=getattr(cfg.trainer, "fid_cache_root", None),
                    fid_real_cache_name=getattr(cfg.trainer, "fid_real_cache_name", None),
                    fid_samples_find_deep=bool(getattr(cfg.trainer, "fid_samples_find_deep", False)),
                    fid_distributed=fid_distributed_eval,
                    given_sudoku_numbers=given_sudoku_numbers,
                    online_encoding=online_encoding,
                    latent_mode=latent_mode,
                    num_classes=n_classes,
                    accuracy_classifier_path=str(cfg.env.classifier_path),
                )
            if is_rank0(rank):
                print(f"[Eval] Results: {eval_results}")
                if wandb_run is not None:
                    wandb_run.log(
                        {f"eval/{key}": value for key, value in eval_results.items()},
                        step=resume_step,
                    )
        else:
            print("[Eval] eval_only requested with no eval_metrics; skipping metric evaluation.")

        if qual_enabled and is_rank0(rank):
            render_labels = _resolve_qual_labels(update_idx=resume_step)
            if render_labels is not None:
                _log_qualitative_rollout(
                    update_idx=resume_step,
                    rollout_generator=_get_eval_generator(),
                    render_labels=render_labels,
                )
        if trainer is None and wandb_run is not None:
            wandb_run.finish()
        return

    grad_logging_cfg = cfg.trainer.gradient_logging
    default_grad_interval = max(1, int(cfg.grpo.log_interval))
    log_gradients_enabled = False
    grad_log_prefix = "gradients/policy"
    grad_log_histograms = True
    grad_max_histograms = 4
    grad_log_interval = default_grad_interval
    grad_log_per_parameter = False
    grad_log_per_layer = True
    grad_layer_keywords: Optional[List[str]] = None
    if grad_logging_cfg is not None:
        log_gradients_enabled = bool(grad_logging_cfg.get("enabled", False))
        grad_log_prefix = str(grad_logging_cfg.get("prefix", grad_log_prefix))
        grad_log_histograms = bool(
            grad_logging_cfg.get("log_histograms", grad_log_histograms)
        )
        grad_max_histograms = int(
            grad_logging_cfg.get("max_histograms", grad_max_histograms)
        )
        grad_log_interval = max(
            1, int(grad_logging_cfg.get("interval", grad_log_interval))
        )
        grad_log_per_parameter = bool(
            grad_logging_cfg.get("per_parameter", grad_log_per_parameter)
        )
        grad_log_per_layer = bool(grad_logging_cfg.get("per_layer", grad_log_per_layer))
        keywords_value = grad_logging_cfg.get("layer_keywords", None)
        if keywords_value is not None:
            if isinstance(keywords_value, (list, tuple)):
                grad_layer_keywords = [str(item) for item in keywords_value]
            else:
                grad_layer_keywords = [str(keywords_value)]

    running_return_mean: Optional[float] = None
    running_return_momentum = 0.1
    grpo_group_size = max(1, int(cfg.grpo.group_size))
    greedy_cfg = getattr(cfg.trainer, "greedy_success_rate", None)
    greedy_rate_enabled = bool(greedy_cfg and greedy_cfg.get("enabled", True))
    greedy_rate_interval = int(greedy_cfg.get("interval", log_interval)) if greedy_cfg else log_interval
    greedy_rate_interval = max(1, greedy_rate_interval)
    signal_noise_cfg = getattr(cfg.trainer, "signal_noise", None)
    signal_noise_enabled = bool(signal_noise_cfg and signal_noise_cfg.get("enabled", False))
    signal_noise_interval = (
        int(signal_noise_cfg.get("interval", log_interval))
        if signal_noise_cfg is not None
        else log_interval
    )
    signal_noise_interval = max(1, signal_noise_interval)
    rollout_timing_cfg = getattr(cfg.trainer, "rollout_timing", None)
    rollout_timing_enabled = bool(
        rollout_timing_cfg and rollout_timing_cfg.get("enabled", False)
    )
    rollout_timing_interval = (
        max(1, int(rollout_timing_cfg.get("interval", log_interval)))
        if rollout_timing_cfg is not None
        else log_interval
    )
    log_prob_logging_enabled = bool(getattr(env, "log_prob_reward", False))
    log_logprob_by_step = log_prob_logging_enabled and bool(
        cfg.trainer.get("log_logprob_by_step", False)
    )
    log_logprob_by_step_interval = (
        max(1, int(cfg.trainer.get("log_logprob_by_step_interval", log_interval)))
        if log_logprob_by_step
        else 0
    )
    if bool(cfg.trainer.get("log_logprob_by_step", False)) and not log_prob_logging_enabled:
        print(
            "[Logging] Disabled log-prob diagnostics because env.reward.log_prob_reward is false."
        )
    policy_module = policy.module if hasattr(policy, "module") else policy
    policy_has_sequence_logits = hasattr(policy_module, "sequence_logits")

    for update_idx in range(start_update, total_updates + 1):
        policy_viz_fig = None  # Initialize visualization figure for this iteration
        if distributed and isinstance(dataloader.sampler, DistributedSampler):
            dataloader.sampler.set_epoch(update_idx)
        if (
            distributed
            and generator_dataloader is not dataloader
            and isinstance(generator_dataloader.sampler, DistributedSampler)
        ):
            generator_dataloader.sampler.set_epoch(update_idx)
        if device.type == "cuda":
            tic = torch.cuda.Event(enable_timing=True)
            toc = torch.cuda.Event(enable_timing=True)
            tic.record()
        else:
            tic = time.time()
        given_ratio = _sample_given_ratio_for_update(
            given_ratio_cfg,
            sampling_mode=given_ratio_sampling,
            base_batch_size=int(cfg.trainer.batch_size),
            device=device,
        )
        want_policy_viz = bool(
            log_policy_heatmaps
            and (update_idx % policy_viz_interval == 0 or update_idx == 1)
        )
        want_generator_viz = bool(
            log_generator_logprob_heatmaps
            and (update_idx % policy_viz_interval == 0 or update_idx == 1)
        )
        want_signal_noise = bool(
            signal_noise_enabled
            and (update_idx % signal_noise_interval == 0 or update_idx == 1)
        )
        need_step_states = (
            (not policy_has_sequence_logits)
            or bool(getattr(cfg.grpo, "debug_cache_compare", False))
            or want_policy_viz
            or want_generator_viz
            or want_signal_noise
        )
        rollout_generator = select_model_for_eval(generator_base, ema_model)
        with swap_env_generator(env, rollout_generator):
            with torch.no_grad():
                trajectory = collect_episode(
                    env,
                    policy,
                    device,
                    given_ratio,
                    group_size=grpo_group_size,
                    policy_amp_context=policy_amp_context,
                    generator_amp_context=generator_amp_context,
                    store_step_states=need_step_states,
                    collect_timing=rollout_timing_enabled,
                )
        greedy_rate_value = None
        if greedy_rate_enabled and (update_idx % greedy_rate_interval == 0 or update_idx == 1):
            init_state = trajectory.get("init_state")
            if isinstance(init_state, dict):
                with swap_env_generator(env, rollout_generator):
                    greedy_rate_value = greedy_success_rate(
                        env,
                        policy.module if hasattr(policy, "module") else policy,
                        init_state=init_state,
                        policy_amp_context=policy_amp_context,
                        generator_amp_context=generator_amp_context,
                    )

        # Visualize policy probabilities
        policy_viz_fig = None
        generator_logprob_viz_fig = None
        viz_step_idx = None
        if (want_policy_viz or want_generator_viz) and len(trajectory.get("histories", [])) > 0:
            viz_step_idx = torch.randint(0, len(trajectory["histories"]), (1,)).item()
        if want_policy_viz:
            init_state = trajectory.get("init_state")
            if init_state is not None and isinstance(init_state, dict):
                given_mask = init_state.get("given_mask")
                gt_digits = init_state.get("gt_digits")

                if given_mask is not None and viz_step_idx is not None:
                    try:
                        # Use the shared sampled step across policy and generator visualizations.
                        history = trajectory["histories"][viz_step_idx]
                        history_idx = trajectory["history_idx"][viz_step_idx]
                        mask = trajectory["masks"][viz_step_idx]
                        active_steps = trajectory.get("active")
                        done_mask_viz = None
                        if active_steps is not None and active_steps.shape[0] > viz_step_idx:
                            done_mask_viz = ~active_steps[viz_step_idx].to(
                                device=mask.device, dtype=torch.bool
                            )
                        policy_mask = _ensure_policy_candidate_mask(mask, done_mask_viz)
                        unavailable_mask = mask.logical_not()
                        condition_steps = trajectory.get("conditions")
                        condition = (
                            condition_steps[viz_step_idx]
                            if condition_steps is not None
                            else trajectory.get("condition")
                        )

                        # Run policy forward to get probabilities
                        with torch.no_grad():
                            policy_module = policy.module if hasattr(policy, "module") else policy
                            policy_out = policy_module(
                                history,
                                history_idx,
                                policy_mask,
                                condition,
                                cache=None,
                            )
                            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
                            policy_probs = dist.probs

                        # Create visualization
                        policy_viz_fig = visualize_sudoku_policy_heatmap(
                            policy_probs=policy_probs,
                            given_mask=given_mask,
                            unavailable_mask=unavailable_mask,
                            gt_digits=gt_digits,
                            batch_idx=0,
                            grid_size=grid_side,
                            title=f"Policy Heatmap - Step {update_idx}",
                            save_path=f"{cfg.run.output_dir}/policy_viz/heatmap_step_{update_idx:06d}.png" if is_rank0(rank) else None,
                        )

                        if is_rank0(rank):
                            print(f"✓ Created policy visualization for step {update_idx}")

                    except Exception as e:
                        print(f"Warning: Failed to create policy visualization: {e}")
                        policy_viz_fig = None
        if want_generator_viz:
            with swap_env_generator(env, rollout_generator):
                init_state = trajectory.get("init_state")
                if init_state is not None and isinstance(init_state, dict):
                    given_mask = init_state.get("given_mask")
                    gt_digits = init_state.get("gt_digits")

                    if (
                        given_mask is not None
                        and viz_step_idx is not None
                        and len(trajectory.get("actions", [])) > 0
                    ):
                        try:
                            history = trajectory["histories"][viz_step_idx][:1]
                            history_idx = trajectory["history_idx"][viz_step_idx][:1]
                            mask = trajectory["masks"][viz_step_idx]
                            unavailable_mask = mask.logical_not()
                            history_mask = None
                            if trajectory.get("history_masks"):
                                history_mask = trajectory["history_masks"][viz_step_idx][:1]
                            elif history_idx is not None:
                                history_mask = history_idx >= 0
                            condition_steps = trajectory.get("conditions")
                            condition = (
                                condition_steps[viz_step_idx]
                                if condition_steps is not None
                                else trajectory.get("condition")
                            )
                            if condition is not None:
                                condition = condition[:1]
                            with torch.no_grad():
                                gen = env.generator
                                num_patches = int(given_mask.shape[1])
                                query_all = torch.arange(
                                    num_patches, device=history.device
                                ).view(1, -1)
                                # generate() uses cross-attn only; all queries see full history without interacting.
                                _, _, log_prob_grid = gen.generate(
                                    history,
                                    history_idx,
                                    query_idx=query_all,
                                    condition=condition,
                                    history_mask=history_mask,
                                    return_log_prob=True,
                                    log_prob_use_jacfwd=env.log_prob_reward_jacfwd,
                                    divergence_method=env.divergence_method,
                                    hutchinson_noise_type=env.hutchinson_noise_type,
                                    hutchinson_samples=env.hutchinson_samples,
                                    log_prob_compile=env.log_prob_reward_compile,
                                )
                            generator_logprob_viz_fig = visualize_sudoku_value_heatmap(
                                values=log_prob_grid,
                                given_mask=given_mask,
                                unavailable_mask=unavailable_mask,
                                gt_digits=gt_digits,
                                batch_idx=0,
                                grid_size=grid_side,
                                title=(
                                    "Generator Log-Prob Heatmap "
                                    f"(Sampled per location) - Step {update_idx}"
                                ),
                                cmap="YlOrRd",
                                colorbar_label="Log Prob",
                                legend_label="Generator log-prob",
                                save_path=(
                                    f"{cfg.run.output_dir}/policy_viz/logprob_heatmap_step_{update_idx:06d}.png"
                                    if is_rank0(rank)
                                    else None
                                ),
                            )

                            if is_rank0(rank):
                                print(
                                    f"✓ Created generator log-prob visualization for step {update_idx}"
                                )
                        except Exception as e:
                            print(
                                f"Warning: Failed to create generator log-prob visualization: {e}"
                            )
                            generator_logprob_viz_fig = None

        if device.type == "cuda":
            toc.record()
            torch.cuda.synchronize()
            collection_time = tic.elapsed_time(toc) / 1000.0  # convert
        else:
            collection_time = time.time() - tic
        print(f"[Timing] Episode collection took {collection_time:.3f}s")
        rollout_timing_stats = trajectory.get("timing")
        rollout_timing_metrics: Dict[str, float] = {}
        if (
            rollout_timing_enabled
            and isinstance(rollout_timing_stats, dict)
            and (
                update_idx % rollout_timing_interval == 0
                or update_idx == start_update
            )
        ):
            steps_value = float(rollout_timing_stats.get("rollout/steps", 0.0))
            active_rows_value = float(
                rollout_timing_stats.get("rollout/active_rows", 0.0)
            )
            rollout_timing_metrics = {
                f"rollout_timing/{key}": float(value)
                for key, value in rollout_timing_stats.items()
                if isinstance(value, (int, float))
            }
            if steps_value > 0.0:
                rollout_timing_metrics[
                    "rollout_timing/rollout_ms_per_step"
                ] = 1000.0 * float(collection_time) / steps_value
                if active_rows_value > 0.0:
                    rollout_timing_metrics[
                        "rollout_timing/rollout_ms_per_active_row"
                    ] = (
                        1000.0 * float(collection_time) / active_rows_value
                    )
            top_timing = sorted(
                (
                    (k, float(v))
                    for k, v in rollout_timing_stats.items()
                    if isinstance(v, (int, float)) and k != "rollout/steps"
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:6]
            if top_timing and is_rank0(rank):
                summary = " | ".join(f"{k}={v:.3f}s" for k, v in top_timing)
                print(f"[Timing][Rollout Breakdown] {summary}")

        rewards = trajectory["rewards"]
        active_mask = trajectory.get("active")
        if active_mask is None:
            active_mask = torch.ones_like(rewards, dtype=torch.bool)
        else:
            active_mask = active_mask.to(device=rewards.device, dtype=torch.bool)
        active_float = active_mask.to(dtype=rewards.dtype)
        predicted_steps = active_float.sum(dim=0).clamp_min(1.0)
        # Logging metric: mean reward per predicted step.
        normalized_rewards = rewards / predicted_steps.unsqueeze(0)
        gamma = float(cfg.grpo.gamma)
        use_terminal_reward = bool(cfg.grpo.get("outcome_terminal_only", False))
        if use_terminal_reward:
            returns = rewards[-1]
        else:
            steps = torch.arange(
                rewards.shape[0], device=rewards.device, dtype=rewards.dtype
            ).view(-1, 1)
            if gamma == 1.0:
                discount_factors = torch.ones_like(steps)
            else:
                discount_factors = torch.pow(
                    torch.tensor(gamma, device=rewards.device, dtype=rewards.dtype),
                    steps,
                )
            discounted_rewards = rewards * discount_factors
            discounted_active = active_float * discount_factors
            returns = discounted_rewards.sum(dim=0)
            returns = returns / discounted_active.sum(dim=0).clamp_min(1.0)

        # GRPO: combine outcome- and process-style advantages if configured.
        remainder = rewards.shape[1] % grpo_group_size
        if remainder != 0:
            raise ValueError(
                f"Batch size must be divisible by group_size for GRPO normalization "
                f"(got batch={rewards.shape[1]}, group_size={grpo_group_size}). "
                "Ensure drop_last=True and env/group sizing are aligned."
            )
        returns_grouped = returns.view(-1, grpo_group_size)
        mean = returns_grouped.mean(dim=-1, keepdim=True)
        return_std_per_group = returns_grouped.std(dim=-1, unbiased=False)
        adv_norm_eps = float(cfg.grpo.adv_norm_eps)
        outcome_coef = float(cfg.grpo.get("outcome_coef", 1.0))
        process_coef = float(cfg.grpo.get("process_coef", 0.0))

        outcome_adv = torch.zeros_like(rewards)
        if outcome_coef != 0.0:
            std = return_std_per_group.unsqueeze(-1).clamp_min(adv_norm_eps)
            advantages_per_traj = (returns_grouped - mean) / std
            advantages_per_traj = advantages_per_traj.view_as(returns)
            outcome_adv = advantages_per_traj.unsqueeze(0).expand_as(rewards)

        process_adv = torch.zeros_like(rewards)
        if process_coef != 0.0:
            process_adv = compute_process_advantages(
                rewards, active_mask, grpo_group_size, gamma, eps=adv_norm_eps
            )

        if outcome_coef == 0.0 and process_coef == 0.0:
            raise ValueError(
                "At least one of grpo.outcome_coef or grpo.process_coef must be non-zero."
            )
        advantages = outcome_coef * outcome_adv + process_coef * process_adv

        adv_mean = advantages.mean()
        adv_std = advantages.std(unbiased=False)
        final_valid = trajectory.get("final_valid")
        if final_valid is not None:
            success_rate = final_valid.float().mean().item()
        else:
            success_rate = (returns > 0.0).float().mean().item()
        groups_with_signal = (
            (return_std_per_group > float(cfg.grpo.adv_norm_eps)).float().mean().item()
        )
        valid_prefix_len_mean = None
        valid_prefix_fraction_mean = None
        first_invalid_step = None
        valids = trajectory.get("valids")
        if valids is not None and valids.numel() > 0:
            valid_mask = valids.to(torch.bool)
            invalid_mask = ~valid_mask
            has_invalid = invalid_mask.any(dim=0)
            first_invalid_step = invalid_mask.float().argmax(dim=0)
            default_step = torch.full_like(first_invalid_step, valid_mask.shape[0])
            first_invalid_step = torch.where(
                has_invalid, first_invalid_step, default_step
            )
            start_t_per_sample = trajectory.get("start_t_per_sample")
            if (
                torch.is_tensor(start_t_per_sample)
                and start_t_per_sample.shape[0] == first_invalid_step.shape[0]
            ):
                first_invalid_step_global = first_invalid_step + start_t_per_sample.to(
                    device=first_invalid_step.device, dtype=first_invalid_step.dtype
                )
            else:
                start_t = int(trajectory.get("start_t", 0))
                first_invalid_step_global = first_invalid_step + start_t
            first_invalid_step = first_invalid_step_global
            valid_prefix_len_mean = float(first_invalid_step.float().mean().item())
            valid_prefix_fraction_mean = float(
                (first_invalid_step.float() / float(env.seq_len)).mean().item()
            )
        log_prob_step_metrics: Dict[str, float] = {}
        log_prob_step_table_data: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        if log_logprob_by_step:
            log_probs = trajectory.get("log_probs")
            if log_probs is not None:
                step_mask = active_mask
                if step_mask is None:
                    step_mask = torch.ones_like(log_probs, dtype=torch.bool)
                else:
                    if step_mask.shape != log_probs.shape:
                        max_t = min(step_mask.shape[0], log_probs.shape[0])
                        max_b = min(step_mask.shape[1], log_probs.shape[1])
                        step_mask = step_mask[:max_t, :max_b]
                        log_probs = log_probs[:max_t, :max_b]
                    step_mask = step_mask.to(device=log_probs.device, dtype=torch.bool)
                mask_f = step_mask.to(dtype=log_probs.dtype)
                counts = mask_f.sum(dim=1)
                step_means = (log_probs * mask_f).sum(dim=1) / counts.clamp(min=1)
                centered = (log_probs - step_means.unsqueeze(1)) * mask_f
                step_var = (centered.pow(2)).sum(dim=1) / counts.clamp(min=1)
                step_std = step_var.sqrt()
                valid_steps = counts > 0
                if valid_steps.any():
                    step_means_valid = step_means[valid_steps]
                    step_std_valid = step_std[valid_steps]
                    start_t = int(trajectory.get("start_t", 0))
                    step_indices = torch.arange(
                        start_t,
                        start_t + log_probs.shape[0],
                        device=log_probs.device,
                    )[valid_steps]
                    first_mean = step_means_valid[0]
                    last_mean = step_means_valid[-1]
                    delta = last_mean - first_mean
                    step_span = int(
                        step_indices[-1].item() - step_indices[0].item()
                    )
                    slope = float(delta.item()) / float(step_span) if step_span > 0 else 0.0
                    log_prob_step_metrics = {
                        "log_prob_step_mean_first": float(first_mean.item()),
                        "log_prob_step_mean_last": float(last_mean.item()),
                        "log_prob_step_delta": float(delta.item()),
                        "log_prob_step_slope": slope,
                        "log_prob_step_mean": float(step_means_valid.mean().item()),
                        "log_prob_step_std_mean": float(step_std_valid.mean().item()),
                    }
                    log_prob_step_table_data = (
                        step_indices.detach(),
                        step_means_valid.detach(),
                        step_std_valid.detach(),
                    )
        # Reward variance diagnostics.
        # - within-group: var across samples inside each GRPO group (per step)
        # - between-groups: var across group means (per step)
        grouped_rewards = rewards.view(
            rewards.shape[0], -1, grpo_group_size
        )  # (T, G, group_size)
        per_step_within_group_reward_var = grouped_rewards.var(
            dim=2, unbiased=False
        )  # (T, G)
        per_step_reward_var = per_step_within_group_reward_var.mean()

        per_step_group_reward_mean = grouped_rewards.mean(dim=2)  # (T, G)
        per_step_between_group_reward_var = per_step_group_reward_mean.var(
            dim=1, unbiased=False
        )  # (T,)
        within_var_mean = per_step_within_group_reward_var.mean(dim=1)  # (T,)
        per_step_between_group_reward_var_corrected = (
            per_step_between_group_reward_var
            - (within_var_mean / float(grpo_group_size))
        )
        per_step_between_group_reward_var_corrected = (
            per_step_between_group_reward_var_corrected.clamp_min(0.0)
        )
        per_step_between_group_reward_var_mean = (
            per_step_between_group_reward_var_corrected.mean()
        )
        # Track EMA of episode return (sum over time) rather than mean over all steps.
        episode_return = rewards.sum(dim=0).mean().item()
        if running_return_mean is None:
            running_return_mean = episode_return
        else:
            running_return_mean = (
                running_return_mean * (1.0 - running_return_momentum)
                + episode_return * running_return_momentum
            )
        # measure GRPO update time
        if device.type == "cuda":
            tic.record()
        else:
            tic = time.time()
        stats = grpo_update(
            policy,
            optimiser,
            trajectory,
            advantages,
            cfg.grpo,
            dim_patch,
            policy_amp_context=policy_amp_context,
        )
        if device.type == "cuda":
            toc.record()
            torch.cuda.synchronize()
            update_time = tic.elapsed_time(toc) / 1000.0
        else:
            update_time = time.time() - tic
        print(f"[Timing] GRPO update took {update_time:.3f}s")

        generator_loss_value: Optional[float] = None
        if optimiser_generator is not None:
            with torch.no_grad():
                # time to update generator
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                use_tf_rollout = bool(getattr(cfg.trainer, "generator_teacher_forcing", False))
                gen_trajectory = collect_episode(
                    generator_env,
                    policy,
                    device,
                    given_ratio,
                    group_size=1,
                    policy_amp_context=policy_amp_context,
                    generator_amp_context=generator_amp_context,
                    store_step_states=False,
                    fast_rollout=use_tf_rollout,
                )
            
            gen_stats = generator_update(
                generator,
                optimiser_generator,
                gen_trajectory,
                env=generator_env,
                max_grad_norm=float(cfg.grpo.max_grad_norm),
                generator_amp_context=generator_amp_context,
            )
            if ema_model is not None and gen_stats.get("updates", 0) > 0:
                ema_model.update()
            end_event.record()
            torch.cuda.synchronize()
            gen_update_time = start_event.elapsed_time(end_event) / 1000.0
            print(f"[Timing] Generator update took {gen_update_time:.3f}s")
            if gen_stats.get("updates", 0) > 0:
                generator_loss_value = float(gen_stats["generator_loss"])

        if log_gradients_enabled and (update_idx % grad_log_interval == 0):
            log_gradients_to_wandb(
                policy,
                wandb_run,
                step=update_idx,
                prefix=grad_log_prefix,
                log_histograms=grad_log_histograms,
                max_histograms=grad_max_histograms,
                per_parameter=grad_log_per_parameter,
                per_layer=grad_log_per_layer,
                layer_keywords=grad_layer_keywords,
            )

        episode_reward = rewards.sum(dim=0).mean().item()
        # track the average given ratio used this iteration for logging
        metrics = {
            "reward": episode_reward,
            "normalized_reward": normalized_rewards.sum(dim=0).mean().item(),
            "policy_loss": stats["policy_loss"],
            "entropy": stats["entropy"],
            "entropy_raw": stats.get("entropy_raw", 0.0),
            "approx_kl": stats["approx_kl"],
            "clipfrac": stats["clipfrac"],
            "grad_norm": stats["grad_norm"],
            "collection_time": collection_time,
            "update_time": update_time,
            "adv_mean": float(adv_mean.detach().item()),
            "adv_std": float(adv_std.detach().item()),
            "success_rate": success_rate,
            "groups_with_signal": groups_with_signal,
            # Back-compat alias: these used to be batch-wide; now they are within-group.
            "reward_var_per_step_mean": float(per_step_reward_var.detach().item()),
            "reward_var_per_step_within_mean": float(
                per_step_reward_var.detach().item()
            ),
            "reward_var_per_step_between_mean": float(
                per_step_between_group_reward_var_mean.detach().item()
            ),
            "running_return_mean": float(running_return_mean),
        }
        if rollout_timing_metrics:
            metrics.update(rollout_timing_metrics)
        given_ratio_logged = trajectory.get("given_ratio")
        if torch.is_tensor(given_ratio_logged) and given_ratio_logged.numel() > 0:
            given_ratio_logged = given_ratio_logged.to(dtype=torch.float32)
            metrics["given_ratio"] = float(given_ratio_logged.mean().item())
            metrics["given_ratio_std"] = float(
                given_ratio_logged.std(unbiased=False).item()
            )
            metrics["given_ratio_min"] = float(given_ratio_logged.min().item())
            metrics["given_ratio_max"] = float(given_ratio_logged.max().item())
        log_prob_sample_var = trajectory.get("log_prob_sample_var")
        log_prob_mean_var = trajectory.get("log_prob_mean_var")
        if log_prob_sample_var is not None:
            metrics["log_prob_sample_var_mean"] = float(
                log_prob_sample_var.mean().item()
            )
            metrics["log_prob_sample_std_mean"] = float(
                log_prob_sample_var.sqrt().mean().item()
            )
            if log_prob_mean_var is not None:
                metrics["log_prob_mean_var_mean"] = float(
                    log_prob_mean_var.mean().item()
                )
        if greedy_rate_value is not None:
            metrics["success_rate_greedy"] = float(greedy_rate_value)
        if "cache_seq_logprob_abs_mean" in stats:
            metrics["cache_seq_logprob_abs_mean"] = stats["cache_seq_logprob_abs_mean"]
            metrics["cache_seq_logprob_abs_max"] = stats["cache_seq_logprob_abs_max"]
            metrics["cache_seq_action_logprob_abs_mean"] = stats[
                "cache_seq_action_logprob_abs_mean"
            ]
            metrics["cache_seq_action_logprob_abs_max"] = stats[
                "cache_seq_action_logprob_abs_max"
            ]
        if valid_prefix_len_mean is not None:
            metrics["valid_prefix_len_mean"] = valid_prefix_len_mean
        if valid_prefix_fraction_mean is not None:
            metrics["valid_prefix_fraction"] = valid_prefix_fraction_mean
        if generator_loss_value is not None:
            metrics["generator_loss"] = generator_loss_value
        if log_prob_step_metrics:
            metrics.update(log_prob_step_metrics)
        diagnostics_metrics: Dict[str, float] = {}
        final_valid = trajectory.get("final_valid")
        final_l1 = trajectory.get("final_l1")
        if final_l1 is None:
            with swap_env_generator(env, rollout_generator):
                final_l1 = _compute_final_sudoku_l1(trajectory, env)
        accumulated_log_probs = trajectory.get("accumulated_log_probs")
        log_prob_l1_effect_rows: List[Tuple[int, float, float, float, float]] = [
            (k, float("nan"), 0.0, 0.0, 0.0) for k in range(1, 7)
        ]

        if final_l1 is not None and final_l1.numel() > 0:
            l1_values = final_l1.to(dtype=torch.float32)
            diagnostics_metrics["L1_mean"] = float(l1_values.mean().item())

        if (
            log_prob_logging_enabled
            and accumulated_log_probs is not None
            and final_valid is not None
        ):
            log_probs = accumulated_log_probs.to(dtype=torch.float32)
            valid_mask = final_valid.to(torch.bool)
            invalid_mask = ~valid_mask

            n_valid = int(valid_mask.sum().item())
            n_invalid = int(invalid_mask.sum().item())
            diagnostics_metrics["log_prob_valid_count"] = float(n_valid)
            diagnostics_metrics["log_prob_invalid_count"] = float(n_invalid)

            valid_logprobs: Optional[Tensor] = None
            invalid_logprobs: Optional[Tensor] = None
            if n_valid > 0:
                valid_logprobs = log_probs[valid_mask]
                diagnostics_metrics["log_prob_valid_mean"] = float(
                    valid_logprobs.mean().item()
                )
                diagnostics_metrics["log_prob_valid_std"] = float(
                    valid_logprobs.std(unbiased=False).item()
                )

            if n_invalid > 0:
                invalid_logprobs = log_probs[invalid_mask]
                diagnostics_metrics["log_prob_invalid_mean"] = float(
                    invalid_logprobs.mean().item()
                )
                diagnostics_metrics["log_prob_invalid_std"] = float(
                    invalid_logprobs.std(unbiased=False).item()
                )

            if valid_logprobs is not None and invalid_logprobs is not None:
                separation = valid_logprobs.mean() - invalid_logprobs.mean()
                diagnostics_metrics["log_prob_separation"] = float(separation.item())
                cohens_d = _cohens_d(valid_logprobs, invalid_logprobs)
                if cohens_d is not None:
                    diagnostics_metrics["log_prob_cohens_d"] = cohens_d
            if final_l1 is not None and final_l1.shape[0] == log_probs.shape[0]:
                correct_mask = final_l1 == 0
                n_correct = int(correct_mask.sum().item())
                if n_correct > 0:
                    correct_logprobs = log_probs[correct_mask]
                    effect_rows: List[Tuple[int, float, float, float, float]] = []
                    for l1_bucket in range(1, 7):
                        bucket_mask = final_l1 == l1_bucket
                        n_bucket = int(bucket_mask.sum().item())
                        cohens_d = None
                        if n_bucket > 0:
                            bucket_logprobs = log_probs[bucket_mask]
                            cohens_d = _cohens_d(correct_logprobs, bucket_logprobs)
                        effect_rows.append(
                            (
                                l1_bucket,
                                float(cohens_d) if cohens_d is not None else float("nan"),
                                float(cohens_d) if cohens_d is not None else 0.0,
                                float(n_bucket),
                                1.0 if cohens_d is not None else 0.0,
                            )
                        )
                    log_prob_l1_effect_rows = effect_rows

        if diagnostics_metrics:
            metrics.update(diagnostics_metrics)
        eval_results: Dict[str, float] = {}
        if eval_interval > 0 and (
            update_idx % eval_interval == 0 or update_idx == start_update
        ):
            should_run_eval = run_eval_all_ranks or is_rank0(rank)
            # Always evaluate all configured givens ranges for consistent curriculum tracking.
            eval_givens = given_sudoku_numbers
            if should_run_eval:
                eval_generator = select_model_for_eval(generator_base, ema_model)
                eval_results = evaluate_policy_metrics(
                    unwrap_model(policy),
                    eval_generator,
                    eval_loader=eval_loader,
                    metrics_cfg=eval_metrics,
                    device=device,
                    num_eval_images=eval_num_images,
                    sample_batch_size=eval_batch_size,
                    vae=vae,
                    vae_scale_factor=vae_scale_factor,
                    sample_mode=eval_sample_mode,
                    real_dataset_path=real_dataset_path,
                    fid_tmp_dir=getattr(cfg.trainer, "fid_tmp_dir", None),
                    fid_cache_root=getattr(cfg.trainer, "fid_cache_root", None),
                    fid_real_cache_name=getattr(cfg.trainer, "fid_real_cache_name", None),
                    fid_samples_find_deep=bool(getattr(cfg.trainer, "fid_samples_find_deep", False)),
                    fid_distributed=fid_distributed_eval,
                    given_sudoku_numbers=eval_givens,
                    online_encoding=online_encoding,
                    latent_mode=latent_mode,
                    num_classes=n_classes,
                    accuracy_classifier_path=str(cfg.env.classifier_path),
                )
                metrics.update(eval_results)
        should_log_wandb = (
            wandb_run is not None
            and is_rank0(rank)
            and (update_idx % log_interval == 0 or update_idx == 1)
        )
        if should_log_wandb:
            wandb_metrics = {
                "train/reward": episode_reward,
                "train/normalized_reward": normalized_rewards.sum(dim=0).mean().item(),
                "train/policy_loss": stats["policy_loss"],
                "train/entropy": stats["entropy"],
                "train/entropy_raw": stats.get("entropy_raw", 0.0),
                "train/approx_kl": stats["approx_kl"],
                "train/clipfrac": stats["clipfrac"],
                "train/grad_norm": stats["grad_norm"],
                "timing/collection_time": collection_time,
                "timing/update_time": update_time,
            }
            if rollout_timing_metrics:
                wandb_metrics.update(rollout_timing_metrics)
            if "cache_seq_logprob_abs_mean" in stats:
                wandb_metrics["train/cache_seq_logprob_abs_mean"] = float(
                    stats["cache_seq_logprob_abs_mean"]
                )
                wandb_metrics["train/cache_seq_logprob_abs_max"] = float(
                    stats["cache_seq_logprob_abs_max"]
                )
                wandb_metrics["train/cache_seq_action_logprob_abs_mean"] = float(
                    stats["cache_seq_action_logprob_abs_mean"]
                )
                wandb_metrics["train/cache_seq_action_logprob_abs_max"] = float(
                    stats["cache_seq_action_logprob_abs_max"]
                )
            if generator_loss_value is not None:
                wandb_metrics["train/generator_loss"] = generator_loss_value
            if diagnostics_metrics:
                l1_mean = diagnostics_metrics.get("L1_mean")
                if l1_mean is not None:
                    wandb_metrics["train/L1_mean"] = float(l1_mean)
                cohens_d = diagnostics_metrics.get("log_prob_cohens_d")
                if cohens_d is not None:
                    wandb_metrics["train/log_prob_cohens_d"] = float(cohens_d)

            # Log policy heatmap visualization
            if policy_viz_fig is not None:
                wandb_metrics["policy_viz/first_iteration_heatmap"] = wandb.Image(policy_viz_fig)
            if generator_logprob_viz_fig is not None:
                wandb_metrics["policy_viz/first_iteration_logprob_heatmap"] = wandb.Image(
                    generator_logprob_viz_fig
                )

            wandb_run.log(wandb_metrics, step=update_idx)
            if eval_results:
                wandb_run.log(
                    {f"eval/{key}": value for key, value in eval_results.items()},
                    step=update_idx,
                )
        # Close policy visualization figure to free memory
        if policy_viz_fig is not None:
            plt.close(policy_viz_fig)
        if generator_logprob_viz_fig is not None:
            plt.close(generator_logprob_viz_fig)
        if ckpt_manager.enabled and is_rank0(rank):
            ckpt_manager.save_step(
                update_idx, lambda step=update_idx: build_payload(step), metrics
            )

        if update_idx % log_interval == 0 or update_idx == 1:
            gen_loss_str = (
                f" generator_loss: {generator_loss_value:.4f}"
                if generator_loss_value is not None
                else ""
            )
            greedy_str = (
                f" greedy_success: {greedy_rate_value:.4f}"
                if greedy_rate_value is not None
                else ""
            )
            cache_compare_str = ""
            if "cache_seq_logprob_abs_mean" in stats:
                cache_compare_str = (
                    " cache_cmp(mean/max/action_mean/action_max): "
                    f"{stats['cache_seq_logprob_abs_mean']:.3e}/"
                    f"{stats['cache_seq_logprob_abs_max']:.3e}/"
                    f"{stats['cache_seq_action_logprob_abs_mean']:.3e}/"
                    f"{stats['cache_seq_action_logprob_abs_max']:.3e}"
                )
            if is_rank0(rank):
                print(
                    f"[Update {update_idx:05d}] "
                    f"reward: {episode_reward:.4f} "
                    f"policy_loss: {stats['policy_loss']:.4f} "
                    f"entropy: {stats['entropy']:.4f} "
                    f"collection_time: {collection_time:.3f}s"
                    f" update_time: {update_time:.3f}s"
                    f"{gen_loss_str}"
                    f"{greedy_str}"
                    f"{cache_compare_str}"
                )
        if qual_enabled and (update_idx % qual_interval == 0) and is_rank0(rank):
            render_labels = _resolve_qual_labels(
                update_idx=update_idx,
                render_conditions=trajectory.get("condition"),
            )
            if render_labels is not None:
                _log_qualitative_rollout(
                    update_idx=update_idx,
                    rollout_generator=rollout_generator,
                    render_labels=render_labels,
                )
        last_metrics = metrics
        last_step = update_idx

    if ckpt_manager.enabled and last_step > 0 and is_rank0(rank):
        ckpt_manager.save_final(
            last_step, lambda step=last_step: build_payload(step), last_metrics
        )

    if cfg.save_policy is not None and last_step > 0 and is_rank0(rank):
        policy_path = Path(to_absolute_path(str(cfg.save_policy)))
        normalized_metrics = _normalize_metrics(last_metrics)
        if ckpt_manager.enabled:
            ckpt_manager.save_to_path(
                policy_path,
                lambda step=last_step: build_payload(step),
                normalized_metrics,
            )
        else:
            payload = build_payload(last_step)
            payload["metrics"] = normalized_metrics
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, policy_path)
        print(f"[Checkpoint] Saved policy to {policy_path}")

    if trainer is None:
        if wandb_run is not None:
            wandb_run.finish()
        if distributed and torch_dist.is_initialized():
            torch_dist.destroy_process_group()


def run(cfg: DictConfig) -> None:
    """Compatibility shim used by legacy call-sites."""
    PolicyTrainer(cfg).train()


class PolicyTrainer(BaseTrainer):
    """Policy trainer using shared BaseTrainer lifecycle."""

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
    ) -> tuple[bool, int, int, int, torch.device]:
        return (
            self.state.distributed,
            self.state.rank,
            self.state.world_size,
            self.state.local_rank,
            self.state.device,
        )

    def _train_loop(self) -> None:
        if self._train_fn is not None:
            self._train_fn(self.cfg)
            return
        _run_policy_training(self.cfg, trainer=self)
