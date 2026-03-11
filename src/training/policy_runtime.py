"""Policy training implementation and trainer wrapper."""

from __future__ import annotations

import time
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as torch_dist
from tqdm.auto import tqdm
import wandb

from src.model_factory import build_generator_from_cfg, resolve_model_meta
from src.env import Environment
from src.policy import PointerPlanner
from src.visualization import save_attention_heatmap
from src.utils import get_vae_scale_factor
from src.vae import AutoencoderKL
from src.grpo import (
    compute_group_advantages,
    compute_process_advantages,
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
    _cohens_d,
    _compute_final_sudoku_l1,
)
from ema_pytorch import EMA
from .distributed import (
    init_distributed,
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
from .policy_checkpointing import load_pretrained_generator
from .policy_rollout import (
    normalize_given_ratio_sampling_mode,
    sample_given_ratio_for_update,
    swap_env_generator,
)
from .checkpoint import (
    CheckpointManager,
    _normalize_metrics,
)
from .config_validation import resolve_policy_evaluation_cfg
from .evaluation_scheduler import EvaluationSchedule
from .observability import resolve_policy_observability
from .policy_evaluation_driver import PolicyEvaluationDriver, PolicyEvaluationInputs
from .param_scoping import (
    apply_generator_trainable_scope,
    collect_trainable_parameters,
    normalize_generator_trainable_scope,
)

WandbRun = Any


def _require_key(mapping: DictConfig | Dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return mapping[key]


def _resolve_generator_given_ratio(
    *,
    policy_given_ratio: float | Tensor,
    given_ratio_cfg: Any,
    sampling_mode: str,
    policy_batch_size: int,
    generator_batch_size: int,
    device: torch.device,
) -> float | Tensor:
    """Return a generator-rollout compatible given-ratio input."""
    if sampling_mode != "per_group":
        return policy_given_ratio
    if generator_batch_size == policy_batch_size:
        return policy_given_ratio
    return sample_given_ratio_for_update(
        given_ratio_cfg,
        sampling_mode=sampling_mode,
        base_batch_size=generator_batch_size,
        device=device,
    )


def _ensure_finite_tensor(value: Tensor, name: str, *, update_idx: int) -> None:
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return
    bad = int((~finite).sum().item())
    total = int(value.numel())
    raise FloatingPointError(
        f"Non-finite tensor '{name}' detected at update {update_idx} "
        f"(bad={bad}/{total})."
    )


def run_policy_training(
    cfg: DictConfig,
    *,
    trainer: Any | None = None,
) -> None:
    if OmegaConf.is_missing(cfg, "generator_checkpoint"):
        raise ValueError("Missing required key 'generator_checkpoint'.")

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
        str(_require_key(cfg.trainer, "generator_trainable_scope", "trainer"))
    )

    if trainer is None:
        dist_timeout_seconds = int(
            _require_key(cfg.trainer, "distributed_timeout_seconds", "trainer")
        )
        distributed, rank, world_size, local_rank = init_distributed(
            timeout_seconds=dist_timeout_seconds
        )
        device_str = cfg.run.device
        if cfg.run.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device requested ({cfg.run.device}) but CUDA is unavailable."
            )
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
    default_precision = str(_require_key(cfg.trainer, "precision", "trainer")).lower()
    policy_precision = str(
        _require_key(cfg.trainer, "policy_precision", "trainer")
    ).lower()
    generator_precision = str(
        _require_key(cfg.trainer, "generator_precision", "trainer")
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
        if OmegaConf.is_missing(cfg, "generator_checkpoint_state_key"):
            raise ValueError("Missing required key 'generator_checkpoint_state_key'.")
        state_dict_key = cfg.generator_checkpoint_state_key
        generator, generator_cfg, generator_ema_state = load_pretrained_generator(
            checkpoint_path,
            device=device,
            freeze=bool(cfg.freeze_generator),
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
    generator_ema_decay = float(_require_key(cfg.trainer, "generator_ema_decay", "trainer"))
    ema_model: EMA | None = None
    if generator_ema_decay > 0.0:
        ema_model = EMA(
            generator_base,
            beta=generator_ema_decay,
            update_after_step=100,
            update_every=1,
            include_online_model=False,
        )
        ema_model.ema_model.eval()
        if generator_ema_state is not None:
            load_ema_state(ema_model, generator_ema_state)
    if bool(_require_key(cfg.trainer, "compile_generator", "trainer")):
        if not hasattr(torch, "compile"):
            raise RuntimeError("trainer.compile_generator=true requires torch.compile support.")
        generator = torch.compile(generator, dynamic=True)

    image_size = int(generator_meta["img_size"])
    patch_size = int(generator_meta["patch_size"])
    img_chs = int(generator_meta["img_channels"])
    num_patches = int(generator_meta["num_patches"])
    dim_patch = int(generator_meta["dim_patch"])
    n_classes = int(generator_meta["n_classes"])
    use_class_conditioning = bool(generator_meta["use_class_conditioning"])

    observability_cfg = resolve_policy_observability(cfg.trainer)
    evaluation_cfg = resolve_policy_evaluation_cfg(cfg.trainer)

    grid_side = int(math.isqrt(num_patches))
    log_attention_heatmaps = observability_cfg.enabled("attention_heatmaps")
    latent_mode = bool(cfg.env.latent)
    online_encoding = bool(_require_key(cfg.trainer, "online_encoding", "trainer"))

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
    generator_batch_size = int(_require_key(cfg.trainer, "generator_batch_size", "trainer"))
    if not generator_training_enabled:
        generator_batch_size = policy_batch_size
    generator_dataloader = dataloader
    if generator_training_enabled and generator_batch_size != policy_batch_size:
        generator_dataloader = build_dataloader(
            cfg.data,
            image_size=image_size,
            img_channels=img_chs,
            batch_size=generator_batch_size,
            loader_batch_size_override=generator_batch_size,
            num_workers=int(cfg.dataloader.num_workers),
            distributed=distributed,
            rank=rank,
            world_size=world_size,
        )
    given_sudoku_numbers_cfg = cfg.data.given_numbers if "given_numbers" in cfg.data else None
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
    eval_batch_size = int(evaluation_cfg.eval_batch_size)
    eval_loader: Optional[DataLoader] = None
    if eval_metrics.get("accuracy"):
        overfit_cfg = cfg.data.overfit if "overfit" in cfg.data else None
        overfit_enabled = False
        if overfit_cfg is not None:
            if "enabled" not in overfit_cfg:
                raise ValueError("Missing required key 'data.overfit.enabled'.")
            overfit_enabled = bool(overfit_cfg.enabled)
        accuracy_eval_split = "train" if overfit_enabled else "val"
        if overfit_enabled:
            print(
                "[Eval] Overfit mode enabled; using training split for accuracy evaluation."
            )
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
    given_ratio_cfg = cfg.env.given_ratio
    if given_ratio_cfg is not None and OmegaConf.is_config(given_ratio_cfg):
        given_ratio_cfg = OmegaConf.to_object(given_ratio_cfg)
    given_ratio_sampling = normalize_given_ratio_sampling_mode(
        cfg.env.given_ratio_sampling
    )

    if "_target_" not in cfg.policy:
        raise ValueError("Missing required key 'policy._target_'.")
    policy_target = str(cfg.policy._target_)
    if policy_target.endswith("GreedySudokuPlanner"):
        from src.greedy_sudoku_policy import GreedySudokuPlanner

        needs_vae = bool(cfg.env.latent)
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
    thinking_mode = str(getattr(policy, "thinking_mode", "none")).strip().lower()
    if thinking_mode != "none":
        raise ValueError(
            "Policy training currently requires policy.thinking_mode='none' because "
            "cached rollout mode enforces append-only history updates."
        )
    policy_base = policy
    policy_ema_decay = float(_require_key(cfg.trainer, "policy_ema_decay", "trainer"))
    policy_ema_model: EMA | None = None
    if policy_ema_decay > 0.0:
        policy_ema_model = EMA(
            policy_base,
            beta=policy_ema_decay,
            update_after_step=100,
            update_every=1,
            include_online_model=False,
        )
        policy_ema_model.ema_model.eval()

    if bool(_require_key(cfg.trainer, "compile_policy", "trainer")):
        if not hasattr(torch, "compile"):
            raise RuntimeError("trainer.compile_policy=true requires torch.compile support.")
        policy = torch.compile(policy, dynamic=True)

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
    if not isinstance(resolved_cfg, dict):
        raise TypeError("Resolved training config must be a mapping.")
    if trainer is None:
        wandb_run = setup_wandb(cfg.logging, resolved_cfg, is_main_process=is_rank0(rank))
    else:
        wandb_run = trainer.wandb_run
    checkpoint_cfg = cfg.trainer.checkpoint
    if trainer is None:
        ckpt_manager = CheckpointManager(checkpoint_cfg)
    else:
        ckpt_manager = trainer.ckpt_manager

    def _get_eval_generator() -> nn.Module:
        return select_model_for_eval(generator_base, ema_model)

    def _get_eval_policy() -> nn.Module:
        return select_model_for_eval(policy, policy_ema_model)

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
        if policy_ema_model is not None:
            payload["policy_ema"] = policy_ema_model.state_dict()
        return payload

    last_metrics: Dict[str, Any] = {}
    last_step = 0
    resume_step = 0
    load_path_cfg = checkpoint_cfg.load_path
    load_strict = bool(checkpoint_cfg.load_strict)
    if load_path_cfg is not None:
        load_path = Path(to_absolute_path(str(load_path_cfg))).expanduser()
        if not load_path.is_file():
            raise ValueError(f"trainer.checkpoint.load_path does not exist: {load_path}")
        payload = torch.load(load_path, map_location=device)
        if "policy_state" not in payload:
            raise ValueError(f"Checkpoint at {load_path} is missing 'policy_state'.")
        if "optim_state" not in payload:
            raise ValueError(f"Checkpoint at {load_path} is missing 'optim_state'.")
        target_policy = policy.module if hasattr(policy, "module") else policy
        target_policy.load_state_dict(payload["policy_state"], strict=load_strict)
        optimiser.load_state_dict(payload["optim_state"])

        if generator_training_enabled:
            if "generator_state" not in payload:
                raise ValueError(
                    f"Checkpoint at {load_path} is missing 'generator_state' while generator training is enabled."
                )
            target_generator = (
                generator.module if hasattr(generator, "module") else generator
            )
            target_generator.load_state_dict(
                payload["generator_state"], strict=load_strict
            )
            if optimiser_generator is not None:
                if "optim_state_generator" not in payload:
                    raise ValueError(
                        f"Checkpoint at {load_path} is missing 'optim_state_generator' while generator training is enabled."
                    )
                optimiser_generator.load_state_dict(payload["optim_state_generator"])
        ema_state = payload.get("ema")
        if ema_model is not None and ema_state is not None:
            load_ema_state(ema_model, ema_state)
        policy_ema_state = payload.get("policy_ema")
        if policy_ema_model is not None and policy_ema_state is not None:
            load_ema_state(policy_ema_model, policy_ema_state)

        if "step" not in payload:
            raise ValueError(f"Checkpoint at {load_path} is missing 'step'.")
        resume_step = int(payload["step"])
        last_metrics = payload.get("metrics", {}) or {}
        last_step = resume_step
        print(f"[Checkpoint] Resumed training from {load_path} at step {resume_step}.")

    total_updates = int(cfg.grpo.total_updates)
    start_update = resume_step + 1
    eval_only = bool(evaluation_cfg.eval_only)
    if start_update > total_updates and not eval_only:
        print(
            f"[Checkpoint] Resume step {resume_step} exceeds total_updates {total_updates}; nothing to do."
        )
        return

    log_interval = int(observability_cfg.interval)
    eval_interval = int(evaluation_cfg.interval)
    if not eval_metrics:
        eval_interval = 0
    eval_schedule = EvaluationSchedule(
        eval_interval=eval_interval,
        log_interval=log_interval,
        start_step=start_update,
    )
    fid_distributed_eval = bool(cfg.trainer.fid_distributed)
    wants_fid_eval = bool(eval_metrics.get("fid")) or bool(
        eval_metrics.get("inception_score")
    )
    run_eval_all_ranks = bool(distributed and fid_distributed_eval and wants_fid_eval)
    eval_sample_mode = str(evaluation_cfg.sample_mode)
    eval_num_images = int(evaluation_cfg.num_images)
    real_dataset_path = cfg.trainer.real_dataset_path

    qual_cfg = dict(observability_cfg.qualitative)
    qual_enabled = observability_cfg.enabled("policy_rollout_sequence")
    qual_interval = int(qual_cfg["interval"])
    qual_num = int(qual_cfg["num_samples"])
    qual_mode = str(qual_cfg["sample_mode"])
    qual_fps = float(qual_cfg["fps"])
    qual_dir = Path(to_absolute_path(str(qual_cfg["dir"])))
    if qual_enabled:
        qual_dir.mkdir(parents=True, exist_ok=True)
    else:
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
        return None

    def _log_qualitative_rollout(
        *,
        update_idx: int,
        rollout_policy: nn.Module,
        rollout_generator: nn.Module,
        render_labels: Tensor,
    ) -> None:
        if not qual_enabled or qual_dir is None or not is_rank0(rank):
            return
        _, _, attention_records, rollout_viz = render_policy_rollout(
            rollout_policy,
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
        if rollout_viz is not None:
            sequence_frames, _ = build_rollout_policy_sequence_artifacts(
                rollout_viz,
                sample_idx=0,
                grid_side=grid_side,
                max_steps=0,
                include_table=False,
                sudoku_evaluator=None,
                highlight_rule_violations=False,
            )
            if sequence_frames is not None:
                sequence_path = (
                    qual_dir / f"update_{update_idx:05d}_sample_00_policy_rollout.gif"
                )
                save_animation(sequence_frames, sequence_path, qual_fps)
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "qualitative/policy_rollout_sequence": wandb.Video(
                                str(sequence_path), format="gif"
                            )
                        },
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

    eval_inputs = PolicyEvaluationInputs(
        metrics_cfg=eval_metrics,
        eval_loader=eval_loader,
        device=device,
        num_eval_images=eval_num_images,
        sample_batch_size=eval_batch_size,
        vae=vae,
        vae_scale_factor=vae_scale_factor,
        sample_mode=eval_sample_mode,
        real_dataset_path=real_dataset_path,
        fid_tmp_dir=cfg.trainer.fid_tmp_dir,
        fid_cache_root=cfg.trainer.fid_cache_root,
        fid_real_cache_name=cfg.trainer.fid_real_cache_name,
        fid_samples_find_deep=bool(cfg.trainer.fid_samples_find_deep),
        fid_distributed=fid_distributed_eval,
        given_sudoku_numbers=given_sudoku_numbers,
        online_encoding=online_encoding,
        latent_mode=latent_mode,
        num_classes=n_classes,
        accuracy_classifier_path=str(cfg.env.classifier_path),
    )

    if eval_only:
        def _eval_only_artifacts(eval_policy: nn.Module, eval_generator: nn.Module) -> None:
            if not (qual_enabled and is_rank0(rank)):
                return
            render_labels = _resolve_qual_labels(update_idx=resume_step)
            if render_labels is not None:
                _log_qualitative_rollout(
                    update_idx=resume_step,
                    rollout_policy=eval_policy,
                    rollout_generator=eval_generator,
                    render_labels=render_labels,
                )

        eval_driver = PolicyEvaluationDriver(
            select_policy=_get_eval_policy,
            select_generator=_get_eval_generator,
            should_run_eval=(run_eval_all_ranks or is_rank0(rank)),
            inputs=eval_inputs,
            artifact_hook=_eval_only_artifacts,
        )
        _eval_policy, _eval_generator, eval_results = eval_driver.run()
        if is_rank0(rank):
            print(f"[Eval] Results: {eval_results}")
            if wandb_run is not None and eval_results:
                wandb_run.log(
                    {f"eval/{key}": value for key, value in eval_results.items()},
                    step=resume_step,
                )
        if trainer is None and wandb_run is not None:
            wandb_run.finish()
        return

    running_return_mean: Optional[float] = None
    running_return_momentum = 0.1
    grpo_group_size = max(1, int(cfg.grpo.group_size))
    rollout_timing_cfg = dict(observability_cfg.rollout_timing)
    rollout_timing_enabled = observability_cfg.enabled("rollout_timing")
    rollout_timing_interval = int(rollout_timing_cfg["interval"])
    log_prob_logging_enabled = bool(env.log_prob_reward)
    policy_module = policy.module if hasattr(policy, "module") else policy
    policy_has_sequence_logits = hasattr(policy_module, "sequence_logits")

    progress_bar = None
    update_iter: Iterator[int]
    if is_rank0(rank):
        total_progress_steps = max(0, total_updates - start_update + 1)
        progress_bar = tqdm(
            range(start_update, total_updates + 1),
            total=total_progress_steps,
            desc="policy-train",
            unit="upd",
            dynamic_ncols=True,
            mininterval=0.5,
            smoothing=0.1,
        )
        update_iter = progress_bar
    else:
        update_iter = iter(range(start_update, total_updates + 1))

    for update_idx in update_iter:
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
        policy_given_ratio = sample_given_ratio_for_update(
            given_ratio_cfg,
            sampling_mode=given_ratio_sampling,
            base_batch_size=int(cfg.trainer.batch_size),
            device=device,
        )
        should_collect_rollout_timing = (
            rollout_timing_enabled
            and (
                update_idx % rollout_timing_interval == 0
                or update_idx == start_update
            )
        )
        need_step_states = not policy_has_sequence_logits
        rollout_generator = select_model_for_eval(generator_base, ema_model)
        with swap_env_generator(env, rollout_generator):
            with torch.no_grad():
                trajectory = collect_episode(
                    env,
                    policy,
                    device,
                    policy_given_ratio,
                    group_size=grpo_group_size,
                    policy_amp_context=policy_amp_context,
                    generator_amp_context=generator_amp_context,
                    store_step_states=need_step_states,
                    collect_timing=should_collect_rollout_timing,
                )
        if device.type == "cuda":
            toc.record()
            torch.cuda.synchronize()
            collection_time = tic.elapsed_time(toc) / 1000.0  # convert
        else:
            collection_time = time.time() - tic
        rollout_timing_stats = trajectory.get("timing")
        rollout_timing_metrics: Dict[str, float] = {}
        if (
            should_collect_rollout_timing
            and isinstance(rollout_timing_stats, dict)
        ):
            steps_value = float(rollout_timing_stats["rollout/steps"])
            active_rows_value = float(rollout_timing_stats["rollout/active_rows"])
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
        rewards = trajectory["rewards"]
        _ensure_finite_tensor(rewards, "trajectory.rewards", update_idx=update_idx)
        rollout_log_probs = trajectory.get("log_probs")
        if torch.is_tensor(rollout_log_probs):
            _ensure_finite_tensor(
                rollout_log_probs,
                "trajectory.log_probs",
                update_idx=update_idx,
            )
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
        use_terminal_reward = bool(cfg.grpo.outcome_terminal_only)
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
        outcome_coef = float(cfg.grpo.outcome_coef)
        process_coef = float(cfg.grpo.process_coef)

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
        _ensure_finite_tensor(advantages, "advantages", update_idx=update_idx)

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
                start_t = int(trajectory["start_t"])
                first_invalid_step_global = first_invalid_step + start_t
            first_invalid_step = first_invalid_step_global
            valid_prefix_len_mean = float(first_invalid_step.float().mean().item())
            valid_prefix_fraction_mean = float(
                (first_invalid_step.float() / float(env.seq_len)).mean().item()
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
        if policy_ema_model is not None and stats["updates"] > 0:
            policy_ema_model.update()
        if device.type == "cuda":
            toc.record()
            torch.cuda.synchronize()
            update_time = tic.elapsed_time(toc) / 1000.0
        else:
            update_time = time.time() - tic

        generator_loss_value: Optional[float] = None
        if optimiser_generator is not None:
            generator_given_ratio = _resolve_generator_given_ratio(
                policy_given_ratio=policy_given_ratio,
                given_ratio_cfg=given_ratio_cfg,
                sampling_mode=given_ratio_sampling,
                policy_batch_size=policy_batch_size,
                generator_batch_size=generator_batch_size,
                device=device,
            )
            with torch.no_grad():
                # time to update generator
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                use_tf_rollout = bool(cfg.trainer.generator_teacher_forcing)
                gen_trajectory = collect_episode(
                    generator_env,
                    policy,
                    device,
                    generator_given_ratio,
                    group_size=1,
                    policy_amp_context=policy_amp_context,
                    generator_amp_context=generator_amp_context,
                    store_step_states=False,
                    fast_rollout=use_tf_rollout,
                    minimal_trajectory=True,
                )
            
            gen_stats = generator_update(
                generator,
                optimiser_generator,
                gen_trajectory,
                env=generator_env,
                max_grad_norm=float(cfg.grpo.max_grad_norm),
                generator_amp_context=generator_amp_context,
            )
            if ema_model is not None and gen_stats["updates"] > 0:
                ema_model.update()
            end_event.record()
            torch.cuda.synchronize()
            gen_update_time = start_event.elapsed_time(end_event) / 1000.0
            if gen_stats["updates"] > 0:
                generator_loss_value = float(gen_stats["generator_loss"])

        episode_reward = rewards.sum(dim=0).mean().item()
        # track the average given ratio used this iteration for logging
        metrics = {
            "reward": episode_reward,
            "normalized_reward": normalized_rewards.sum(dim=0).mean().item(),
            "policy_loss": stats["policy_loss"],
            "entropy": stats["entropy"],
            "entropy_raw": stats["entropy_raw"],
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
        if valid_prefix_len_mean is not None:
            metrics["valid_prefix_len_mean"] = valid_prefix_len_mean
        if valid_prefix_fraction_mean is not None:
            metrics["valid_prefix_fraction"] = valid_prefix_fraction_mean
        if generator_loss_value is not None:
            metrics["generator_loss"] = generator_loss_value
        diagnostics_metrics: Dict[str, float] = {}
        final_valid = trajectory.get("final_valid")
        final_l1 = trajectory.get("final_l1")
        if final_l1 is None:
            with swap_env_generator(env, rollout_generator):
                final_l1 = _compute_final_sudoku_l1(trajectory, env)
        accumulated_log_probs = trajectory.get("accumulated_log_probs")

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
                    for l1_bucket in range(1, 7):
                        bucket_mask = final_l1 == l1_bucket
                        n_bucket = int(bucket_mask.sum().item())
                        cohens_d = None
                        if n_bucket > 0:
                            bucket_logprobs = log_probs[bucket_mask]
                            cohens_d = _cohens_d(correct_logprobs, bucket_logprobs)
                        if cohens_d is not None:
                            metrics[f"log_prob_l1_bucket_{l1_bucket}_cohens_d"] = float(
                                cohens_d
                            )
                            metrics[f"log_prob_l1_bucket_{l1_bucket}_count"] = float(
                                n_bucket
                            )

        if diagnostics_metrics:
            metrics.update(diagnostics_metrics)
        eval_results: Dict[str, float] = {}
        if eval_schedule.should_eval(update_idx):
            eval_driver = PolicyEvaluationDriver(
                select_policy=_get_eval_policy,
                select_generator=_get_eval_generator,
                should_run_eval=(run_eval_all_ranks or is_rank0(rank)),
                inputs=eval_inputs,
            )
            _eval_policy, _eval_generator, eval_results = eval_driver.run()
            metrics.update(eval_results)
        should_log_wandb = (
            wandb_run is not None
            and is_rank0(rank)
            and eval_schedule.should_log(update_idx)
        )
        if should_log_wandb:
            wandb_metrics = {
                "train/reward": episode_reward,
                "train/normalized_reward": normalized_rewards.sum(dim=0).mean().item(),
                "train/policy_loss": stats["policy_loss"],
                "train/entropy": stats["entropy"],
                "train/entropy_raw": stats["entropy_raw"],
                "train/approx_kl": stats["approx_kl"],
                "train/clipfrac": stats["clipfrac"],
                "train/grad_norm": stats["grad_norm"],
                "timing/collection_time": collection_time,
                "timing/update_time": update_time,
            }
            if rollout_timing_metrics:
                wandb_metrics.update(rollout_timing_metrics)
            if generator_loss_value is not None:
                wandb_metrics["train/generator_loss"] = generator_loss_value
            if diagnostics_metrics:
                l1_mean = diagnostics_metrics.get("L1_mean")
                if l1_mean is not None:
                    wandb_metrics["train/L1_mean"] = float(l1_mean)
                cohens_d = diagnostics_metrics.get("log_prob_cohens_d")
                if cohens_d is not None:
                    wandb_metrics["train/log_prob_cohens_d"] = float(cohens_d)

            wandb_run.log(wandb_metrics, step=update_idx)
            if eval_results:
                wandb_run.log(
                    {f"eval/{key}": value for key, value in eval_results.items()},
                    step=update_idx,
                )
        if ckpt_manager.enabled and is_rank0(rank):
            ckpt_manager.save_step(
                update_idx, lambda step=update_idx: build_payload(step), metrics
            )

        if progress_bar is not None:
            progress_bar.set_postfix(
                reward=f"{episode_reward:.4f}",
                collect_s=f"{collection_time:.3f}",
                update_s=f"{update_time:.3f}",
            )

        if eval_schedule.should_log(update_idx):
            gen_loss_str = (
                f" generator_loss: {generator_loss_value:.4f}"
                if generator_loss_value is not None
                else ""
            )
            if is_rank0(rank):
                status_line = (
                    f"[Update {update_idx:05d}] "
                    f"reward: {episode_reward:.4f} "
                    f"policy_loss: {stats['policy_loss']:.4f} "
                    f"entropy: {stats['entropy']:.4f} "
                    f"collection_time: {collection_time:.3f}s"
                    f" update_time: {update_time:.3f}s"
                    f"{gen_loss_str}"
                )
                if progress_bar is not None:
                    progress_bar.write(status_line)
                else:
                    print(status_line)
        if qual_enabled and (update_idx % qual_interval == 0) and is_rank0(rank):
            render_labels = _resolve_qual_labels(
                update_idx=update_idx,
                render_conditions=trajectory.get("condition"),
            )
            if render_labels is not None:
                _log_qualitative_rollout(
                    update_idx=update_idx,
                    rollout_policy=_get_eval_policy(),
                    rollout_generator=rollout_generator,
                    render_labels=render_labels,
                )
        last_metrics = metrics
        last_step = update_idx

    if progress_bar is not None:
        progress_bar.close()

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
