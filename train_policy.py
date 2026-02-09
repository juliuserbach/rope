"""
Hydra-driven training entry point for the pointer-based policy using GRPO.

Run example:
    python train_policy.py generator_checkpoint=/path/to/checkpoint.pt freeze_generator=true
    python train_policy.py freeze_generator=false
"""

from __future__ import annotations

import time
import os
import math
import random
import inspect
import datetime
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Optional, Callable

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import hydra
from hydra.utils import get_class, instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as torch_dist
from torchvision import transforms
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
from src.utils import decode, get_vae_scale_factor, prefill_sudoku_history
from src.vae import AutoencoderKL
from src import fid_eval, mnist_sudoku_evaluation
from data.dataset_wrappers import OverfitSingleSampleDataset
from ema_pytorch import EMA

WandbRun = Any


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_amp_context(device: torch.device, precision: str) -> Callable[[], Any]:
    precision = (precision or "fp32").lower()
    if device.type == "cuda" and precision in {"bf16", "bfloat16"}:
        return lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext


def setup_distributed(timeout_seconds: Optional[int] = None) -> Tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, 0
    if not torch_dist.is_initialized():
        init_kwargs: Dict[str, Any] = {"backend": "nccl"}
        if timeout_seconds is not None and int(timeout_seconds) > 0:
            init_kwargs["timeout"] = datetime.timedelta(seconds=int(timeout_seconds))
        torch_dist.init_process_group(**init_kwargs)
    rank = torch_dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return True, rank, world_size, local_rank


def is_rank0(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module when wrapped by DDP or similar wrappers."""
    return model.module if hasattr(model, "module") else model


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


def select_model_for_eval(training_model: nn.Module, ema_wrapper: EMA | None) -> nn.Module:
    """
    Prefer EMA weights for rollouts/eval when initialized; fall back to online weights.
    """
    base_model = unwrap_model(training_model)
    if ema_wrapper is None:
        return base_model
    try:
        if hasattr(ema_wrapper, "initted") and not bool(ema_wrapper.initted.item()):
            return base_model
    except Exception:
        # If the status check fails, fall back to EMA weights.
        pass
    return ema_wrapper.ema_model


def load_ema_state(ema_wrapper: EMA | None, state: Any) -> None:
    """
    Load EMA weights from either ema_pytorch or legacy checkpoint formats.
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
) -> Tuple[nn.Module, Dict[str, Any], Any]:
    payload = torch.load(checkpoint_path, map_location=device)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(
            "Checkpoint must contain a 'model' state_dict and configuration."
        )

    config = payload.get("config")
    if config is None or "model" not in config:
        raise ValueError(
            "Checkpoint config is missing the 'model' section required for reconstruction."
        )

    model_cfg = config["model"]
    generator, _ = build_generator_from_cfg(model_cfg, device=device)

    generator.load_state_dict(payload["model"])
    ema_state = payload.get("ema")

    if freeze:
        generator.requires_grad_(False)
        generator.eval()

    return generator, model_cfg, ema_state


def build_dataloader(
    data_cfg: DictConfig,
    image_size: int,
    img_channels: int,
    batch_size: int,
    num_workers: int,
    split: str = "train",
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Build a dataloader either by instantiating the structured Hydra config
    (preferred) or by falling back to the legacy root/transform path.
    """
    split_cfg = OmegaConf.select(data_cfg, split, default=None)
    overfit_cfg = OmegaConf.select(data_cfg, "overfit", default=None)
    overfit_enabled = bool(
        overfit_cfg is not None and bool(getattr(overfit_cfg, "enabled", False))
    )
    overfit_splits: list[str] = ["train"]
    if overfit_cfg is not None:
        splits_value = getattr(overfit_cfg, "splits", None)
        if splits_value is not None:
            if isinstance(splits_value, str):
                overfit_splits = [splits_value]
            elif isinstance(splits_value, (list, tuple)):
                overfit_splits = [str(item) for item in splits_value]
            else:
                overfit_splits = [str(splits_value)]

    if isinstance(split_cfg, DictConfig) and "dataset" in split_cfg:
        dataset = instantiate(split_cfg.dataset)
        is_iterable_dataset = isinstance(dataset, torch.utils.data.IterableDataset)
        if overfit_enabled and split in overfit_splits:
            min_length = batch_size
            if distributed and split == "train":
                min_length = batch_size * max(1, world_size)
            length = int(getattr(overfit_cfg, "length", 100_000))
            length = max(length, min_length)
            dataset = OverfitSingleSampleDataset(
                dataset,
                index=int(getattr(overfit_cfg, "index", 0)),
                length=length,
                cache=bool(getattr(overfit_cfg, "cache", True)),
                clone=bool(getattr(overfit_cfg, "clone", True)),
            )
        loader_cfg = getattr(split_cfg, "loader", None)
        loader_kwargs = (
            OmegaConf.to_container(loader_cfg, resolve=True)
            if loader_cfg is not None
            else {}
        )
        if not isinstance(loader_kwargs, dict):
            raise TypeError(f"cfg.data.{split}.loader must resolve to a mapping.")

        collate_cfg = loader_kwargs.pop("collate_fn", None)
        if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
            collate_fn = instantiate(collate_cfg)
        else:
            collate_fn = collate_cfg
        if collate_fn is not None:
            loader_kwargs["collate_fn"] = collate_fn

        loader_kwargs.setdefault("batch_size", batch_size)
        if distributed and split == "train" and not is_iterable_dataset:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            loader_kwargs["sampler"] = sampler
            loader_kwargs["shuffle"] = False
        else:
            if not is_iterable_dataset:
                loader_kwargs.setdefault("shuffle", not (overfit_enabled and split in overfit_splits))
            else:
                loader_kwargs.pop("shuffle", None)
        loader_kwargs.setdefault("drop_last", True)
        loader_kwargs.setdefault("num_workers", num_workers)
        loader_kwargs.setdefault("pin_memory", torch.cuda.is_available())
        resolved_workers = int(loader_kwargs.get("num_workers", 0))
        if resolved_workers > 0:
            loader_kwargs.setdefault("persistent_workers", True)
            loader_kwargs.setdefault("prefetch_factor", 2)
        if is_iterable_dataset and "sampler" in loader_kwargs:
            raise ValueError("IterableDataset does not support an external sampler.")
        return DataLoader(dataset, **loader_kwargs)

    # Legacy fallback
    mean = [0.5] * img_channels
    std = [0.5] * img_channels
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    dataset_cls = get_class(data_cfg.dataset)
    download_flag = bool(getattr(data_cfg, "download", True))
    shuffle_flag = True
    if "train" in data_cfg and "shuffle" in data_cfg.train:
        shuffle_flag = bool(data_cfg.train.shuffle)
    root_attr = "root" if hasattr(data_cfg, "root") else "data_root"
    root_value = getattr(data_cfg, root_attr, None)
    if root_value is None:
        raise ValueError(
            "Legacy data configs must expose either 'root' or 'data_root'."
        )
    root_path = to_absolute_path(str(root_value))
    dataset_kwargs = {
        "train": True,
        "download": download_flag,
        "transform": transform,
    }
    try:
        dataset = dataset_cls(root=root_path, **dataset_kwargs)
    except TypeError:
        dataset = dataset_cls(data_root=root_path, **dataset_kwargs)

    if distributed and split == "train":
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle_flag,
            drop_last=True,
        )
        shuffle_flag = False
    else:
        sampler = None

    if overfit_enabled and split in overfit_splits:
        min_length = batch_size
        if distributed and split == "train":
            min_length = batch_size * max(1, world_size)
        length = int(getattr(overfit_cfg, "length", 100_000))
        length = max(length, min_length)
        dataset = OverfitSingleSampleDataset(
            dataset,
            index=int(getattr(overfit_cfg, "index", 0)),
            length=length,
            cache=bool(getattr(overfit_cfg, "cache", True)),
            clone=bool(getattr(overfit_cfg, "clone", True)),
        )
        shuffle_flag = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def compute_group_advantages(
    returns: Tensor,
    group_size: int,
    eps: float = 1e-5,
) -> Tensor:
    """
    Compute group-relative, zero-mean/unit-std advantages over the batch.
    returns: (B,)
    group_size: number of samples per group; last group can be smaller.
    """
    B = returns.shape[0]
    if group_size <= 0:
        group_size = B
    advantages = torch.zeros_like(returns)
    start = 0
    while start < B:
        end = min(start + group_size, B)
        group = returns[start:end]
        mean = group.mean()
        std = group.std(unbiased=False).clamp_min(eps)
        advantages[start:end] = (group - mean) / std
        start = end
    return advantages


def compute_process_advantages(
    rewards: Tensor,
    active_mask: Tensor,
    group_size: int,
    gamma: float,
    eps: float = 1e-5,
) -> Tensor:
    """
    Compute GRPO process-supervision advantages with per-timestep group-normalized rewards.
    rewards/active_mask: (T, B)
    """
    grouped_rewards = rewards.view(rewards.shape[0], -1, group_size)
    grouped_active = active_mask.view(active_mask.shape[0], -1, group_size)
    active_float = grouped_active.to(rewards.dtype)
    count = active_float.sum(dim=2, keepdim=True).clamp_min(1.0)
    mean = (grouped_rewards * active_float).sum(dim=2, keepdim=True) / count
    var = ((grouped_rewards - mean) ** 2 * active_float).sum(
        dim=2, keepdim=True
    ) / count
    std = var.sqrt().clamp_min(eps)
    normalized_rewards = (grouped_rewards - mean) / std
    normalized_rewards = (normalized_rewards * active_float).view_as(rewards)

    advantages = torch.zeros_like(normalized_rewards)
    running = torch.zeros_like(normalized_rewards[0])
    if gamma == 1.0:
        for t in reversed(range(normalized_rewards.shape[0])):
            running = running + normalized_rewards[t]
            advantages[t] = running
    else:
        for t in reversed(range(normalized_rewards.shape[0])):
            running = normalized_rewards[t] + gamma * running
            advantages[t] = running
    return advantages


@torch.no_grad()
def compute_signal_noise_diagnostics(
    env: Environment,
    trajectory: Dict[str, Any],
    *,
    step_idx: int,
    num_actions: int,
    num_samples: int,
    batch_size: int,
    mode: str,
    include_policy_action: bool,
    share_noise_across_actions: bool,
) -> Dict[str, float]:
    """
    Estimate reward signal vs sampling noise by comparing variance across actions
    (signal) to variance across repeated samples for the same action (noise).
    """
    if num_actions <= 0 or num_samples <= 0 or batch_size <= 0:
        return {}
    histories = trajectory.get("histories")
    history_idx_steps = trajectory.get("history_idx")
    masks = trajectory.get("masks")
    actions = trajectory.get("actions")
    if not histories or not history_idx_steps or not masks or actions is None:
        return {}
    if step_idx < 0 or step_idx >= len(histories):
        return {}
    mode = str(mode).lower().strip()
    if mode not in {"sample", "ground_truth"}:
        raise ValueError("signal_noise mode must be 'sample' or 'ground_truth'.")

    history = histories[step_idx]
    history_idx = history_idx_steps[step_idx]
    mask = masks[step_idx]
    history_masks_list = trajectory.get("history_masks") or []
    history_mask = (
        history_masks_list[step_idx]
        if step_idx < len(history_masks_list)
        else None
    )
    actions_step = actions[step_idx]
    conditions = trajectory.get("conditions")
    condition_step = (
        conditions[step_idx]
        if conditions is not None and conditions.numel() > 0
        else trajectory.get("condition")
    )
    gt_patches = None
    if mode == "ground_truth":
        init_state = trajectory.get("init_state", {})
        gt_patches = init_state.get("gt_patches")
        if gt_patches is None:
            return {}

    device = history.device
    batch_count = min(batch_size, history.shape[0])
    if batch_count <= 0:
        return {}

    base_generator = env.generator
    was_training = base_generator.training
    base_generator.eval()
    try:
        signal_vars: List[Tensor] = []
        noise_vars: List[Tensor] = []
        actions_used = 0
        for b in range(batch_count):
            mask_b = mask[b].to(torch.bool)
            candidate_indices = torch.nonzero(mask_b, as_tuple=False).squeeze(-1)
            if candidate_indices.numel() == 0:
                continue
            selected_actions: List[int] = []
            if include_policy_action:
                policy_action = int(actions_step[b].item())
                if mask_b[policy_action]:
                    selected_actions.append(policy_action)
            remaining = max(0, num_actions - len(selected_actions))
            if remaining > 0:
                candidates = candidate_indices.tolist()
                if selected_actions:
                    selected_set = set(selected_actions)
                    candidates = [idx for idx in candidates if idx not in selected_set]
                if candidates:
                    if remaining >= len(candidates):
                        selected_actions.extend(candidates)
                    else:
                        perm = torch.randperm(len(candidates), device=device)
                        chosen = [candidates[i] for i in perm[:remaining].tolist()]
                        selected_actions.extend(chosen)
            if not selected_actions:
                continue

            history_b = history[b : b + 1]
            history_idx_b = history_idx[b : b + 1]
            history_mask_b = history_mask[b : b + 1] if history_mask is not None else None
            condition_b = condition_step[b : b + 1] if condition_step is not None else None

            action_logs: Dict[int, List[Tensor]] = {action: [] for action in selected_actions}
            for _ in range(num_samples):
                log_prob_noise = None
                if share_noise_across_actions and mode == "sample":
                    log_prob_noise = torch.randn(
                        1,
                        base_generator.dim_patch,
                        device=history_b.device,
                        dtype=history_b.dtype,
                    ).unsqueeze(1)
                for action in selected_actions:
                    log_prob_target = None
                    if mode == "ground_truth":
                        target_patch = gt_patches[b, action]
                        log_prob_target = target_patch.view(1, 1, -1)
                    _, _, log_prob = base_generator.generate(
                        history=history_b,
                        history_idx=history_idx_b,
                        query_idx=history_idx_b.new_tensor([[action]]),
                        condition=condition_b,
                        history_mask=history_mask_b,
                        cache=None,
                        return_log_prob=True,
                        log_prob_target=log_prob_target,
                        log_prob_use_jacfwd=env.log_prob_reward_jacfwd,
                        log_prob_noise=log_prob_noise,
                        divergence_method=env.divergence_method,
                        hutchinson_noise_type=env.hutchinson_noise_type,
                        hutchinson_samples=env.hutchinson_samples,
                    )
                    log_prob_value = log_prob.sum(dim=1).squeeze(0)
                    action_logs[action].append(log_prob_value)
            action_means: List[Tensor] = []
            action_noise_vars: List[Tensor] = []
            for action in selected_actions:
                log_probs_tensor = torch.stack(action_logs[action])
                action_means.append(log_probs_tensor.mean())
                action_noise_vars.append(log_probs_tensor.var(unbiased=False))
            if len(action_means) < 2:
                continue
            action_means_tensor = torch.stack(action_means)
            noise_tensor = torch.stack(action_noise_vars)
            signal_vars.append(action_means_tensor.var(unbiased=False))
            noise_vars.append(noise_tensor.mean())
            actions_used += len(action_means)

        if not signal_vars or not noise_vars:
            return {}
        signal_mean = torch.stack(signal_vars).mean()
        noise_mean = torch.stack(noise_vars).mean()
        snr = signal_mean / (noise_mean + 1e-8)
        return {
            f"diagnostics/signal_noise/{mode}_signal_var": signal_mean.item(),
            f"diagnostics/signal_noise/{mode}_noise_var": noise_mean.item(),
            f"diagnostics/signal_noise/{mode}_snr": snr.item(),
            f"diagnostics/signal_noise/{mode}_actions_avg": float(actions_used) / max(1, len(signal_vars)),
            f"diagnostics/signal_noise/{mode}_step": float(step_idx),
        }
    finally:
        if was_training:
            base_generator.train()


def sample_permutations(
    batch_size: int, num_patches: int, device: torch.device
) -> torch.Tensor:
    """Return a batch of random patch permutations (B, N)."""
    return torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=-1)


def _maybe_encode_patches(
    combo: CombinedGenerator,
    images: Tensor,
    *,
    online_encoding: bool,
    vae: Optional[AutoencoderKL],
    vae_scale_factor: float,
) -> Tensor:
    if not online_encoding:
        return images.to(device=combo.device, dtype=combo.dtype)
    if vae is None:
        raise ValueError("online encoding requested but no VAE was provided.")
    vae_device = next(vae.parameters()).device
    vae_dtype = next(vae.parameters()).dtype
    encoded = vae.encode(images.to(device=vae_device, dtype=vae_dtype)).sample()
    return (encoded * vae_scale_factor).to(device=combo.device, dtype=combo.dtype)


def build_prefill_state(
    combo: CombinedGenerator,
    *,
    images: Tensor,
    given_numbers: Optional[int | List[int] | Tuple[int, int]],
    online_encoding: bool,
    vae: Optional[AutoencoderKL],
    vae_scale_factor: float,
    condition: Optional[Tensor],
    include_canvas: bool = False,
) -> Tuple[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]], Optional[Tensor]]:
    """Prepare a CombinedGenerator state with optional Sudoku givens prefilled."""
    batch_size = images.shape[0]
    base_state = combo.create_state(batch_size, condition=condition)
    _, _, _, _, condition_tensor = base_state
    if not given_numbers:
        return base_state, None

    given_value: int
    if isinstance(given_numbers, (list, tuple)):
        if len(given_numbers) != 2:
            raise ValueError("given_numbers range must have exactly two bounds.")
        low, high = int(given_numbers[0]), int(given_numbers[1])
        given_value = int(
            torch.randint(low, high + 1, (1,), device=combo.device).item()
        )
    else:
        given_value = int(given_numbers)

    patch_source = _maybe_encode_patches(
        combo,
        images,
        online_encoding=online_encoding,
        vae=vae,
        vae_scale_factor=vae_scale_factor,
    )
    patch_tokens = combo.generator.patchify(patch_source.contiguous(), combo.patch_size)
    history, history_idx, _, mask = prefill_sudoku_history(
        patch_tokens=patch_tokens,
        num_given=given_value,
        img_size=combo.height,
        patch_size=combo.patch_size,
        device=combo.device,
        require_uniform=True,
    )
    if history.shape[1] == 0:
        return base_state, None

    history_latent = combo.generator.to_latent(history)

    prefill_state = (history, history_latent, history_idx, mask, condition_tensor)
    canvas = None
    if include_canvas:
        canvas = torch.ones(
            batch_size,
            combo.num_patches,
            combo.dim_patch,
            device=combo.device,
            dtype=combo.dtype,
        )
        valid_mask = history_idx >= 0
        if valid_mask.any():
            batch_idx, step_idx = valid_mask.nonzero(as_tuple=True)
            canvas[batch_idx, history_idx[batch_idx, step_idx]] = history[
                batch_idx, step_idx
            ]
    return prefill_state, canvas


@torch.no_grad()
def evaluate_policy_metrics(
    policy: PointerPlanner,
    generator: torch.nn.Module,
    *,
    eval_loader: Optional[DataLoader],
    metrics_cfg: Dict[str, Any],
    device: torch.device,
    num_eval_images: int,
    sample_batch_size: int,
    vae: Optional[AutoencoderKL],
    vae_scale_factor: float,
    sample_mode: str,
    real_dataset_path: Optional[str | Path],
    fid_tmp_dir: Optional[str | Path],
    fid_cache_root: Optional[str | Path],
    fid_real_cache_name: Optional[str],
    fid_samples_find_deep: bool,
    fid_distributed: bool,
    given_sudoku_numbers: Optional[list[Any]],
    online_encoding: bool,
    latent_mode: bool,
    num_classes: Optional[int],
    accuracy_classifier_path: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate the current policy/generator pair for FID/IS/Sudoku accuracy.
    """
    if not metrics_cfg:
        return {}

    results: Dict[str, float] = {}
    want_fid = bool(metrics_cfg.get("fid"))
    want_is = bool(metrics_cfg.get("inception_score"))
    accuracy_ckpt = metrics_cfg.get("accuracy")
    if accuracy_ckpt and accuracy_classifier_path:
        accuracy_ckpt = accuracy_classifier_path
    real_dataset = metrics_cfg.get("real_dataset_path", None)
    if real_dataset_path is not None:
        real_dataset = real_dataset_path
    if isinstance(real_dataset, str):
        real_dataset = Path(real_dataset)

    sample_mode = sample_mode.lower().strip()
    greedy_sampling = sample_mode == "greedy"

    if want_fid or want_is:
        fid_metrics = fid_eval.evaluate_fid_combined(
            planner=policy,
            generator=generator,
            device=device,
            vae=vae if latent_mode else None,
            num_images=num_eval_images,
            batch_size=sample_batch_size,
            num_classes=num_classes if num_classes and num_classes > 0 else None,
            tmp_dir=fid_tmp_dir,
            sample_mode=(
                sample_mode if sample_mode in {"sample", "greedy"} else "sample"
            ),
            real_dataset_path=real_dataset,
            want_fid=want_fid,
            want_inception_score=want_is,
            cache_root=fid_cache_root,
            real_cache_name=fid_real_cache_name,
            samples_find_deep=bool(fid_samples_find_deep),
            distributed_mode=bool(fid_distributed),
        )
        if want_fid:
            results["fid"] = fid_metrics.get("frechet_inception_distance", float("nan"))
        if want_is:
            results["inception_score_mean"] = fid_metrics.get(
                "inception_score_mean", float("nan")
            )
            results["inception_score_std"] = fid_metrics.get(
                "inception_score_std", float("nan")
            )

    if accuracy_ckpt and eval_loader is not None and given_sudoku_numbers:
        results["accuracy"] = {}
        results["accuracy_l1"] = {}
        for given_numbers in given_sudoku_numbers:
            evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
                classifier_path=str(accuracy_ckpt),
                device=device,
            )
            combo = CombinedGenerator(planner=policy, generator=generator)
            was_policy_train = policy.training
            was_generator_train = generator.training
            policy.eval()
            generator.eval()

            processed = 0
            valid_scores: list[torch.Tensor] = []
            l1_scores: list[torch.Tensor] = []
            max_batches = max(1, math.ceil(num_eval_images / max(sample_batch_size, 1)))
            for batch_idx, batch in enumerate(eval_loader):
                if batch_idx >= max_batches or processed >= num_eval_images:
                    break
                images, labels = batch
                images = images.to(device=device, dtype=combo.dtype, non_blocking=True)
                batch_size = images.size(0)
                if batch_size == 0:
                    continue
                labels_tensor = None
                if labels is not None and hasattr(labels, "to"):
                    labels_tensor = labels.to(device=device, dtype=torch.long, non_blocking=True)

                initial_state, _ = build_prefill_state(
                    combo,
                    images=images,
                    given_numbers=given_numbers,
                    online_encoding=online_encoding,
                    vae=vae,
                    vae_scale_factor=vae_scale_factor,
                    condition=labels_tensor,
                )
                generated, _, _, _ = combo.sample(
                    batch_size=batch_size,
                    greedy=greedy_sampling,
                    initial_state=initial_state,
                )

                if getattr(evaluator, "uses_latent_classifier", False):
                    pred_digits = evaluator.classify_latents(generated)
                else:
                    if vae is None:
                        raise ValueError("Pixel classifier requires a VAE to decode latents.")
                    latents = generated
                    scale = getattr(vae, "scale_factor", None)
                    if scale is None:
                        scale = vae_scale_factor if vae_scale_factor else None
                    if scale is not None:
                        latents = latents / scale
                    decoded = vae.decode(latents)
                    decoded = decoded.add(1).div(2).clamp(0, 1)
                    pred_digits = evaluator.classify_digits(decoded)
                valid, _, l1 = evaluator.is_valid_sudoku_with_mask(pred_digits)
                valid = valid.float()
                valid_scores.append(valid)
                l1_scores.append(l1.to(dtype=torch.float32))
                processed += batch_size
                if processed >= num_eval_images:
                    break

            if valid_scores:
                accuracy = (
                    torch.cat(valid_scores, dim=0)[:num_eval_images].mean().item()
                )
                results["accuracy"][str(given_numbers)] = accuracy
            if l1_scores:
                l1_mean = torch.cat(l1_scores, dim=0)[:num_eval_images].mean().item()
                results["accuracy_l1"][str(given_numbers)] = l1_mean

        if was_policy_train:
            policy.train()
        if was_generator_train:
            generator.train()
    elif accuracy_ckpt and eval_loader is None:
        print(
            "[Eval] Accuracy metric requested but no evaluation dataloader is available; skipping."
        )

    return results


def _stack_padded_histories(
    histories: List[Tensor],
    history_indices: List[Tensor],
    history_masks_list: Optional[List[Tensor]] = None,
    *,
    dim_patch: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    if not histories:
        empty_hist = torch.zeros(0, 0, 0, dim_patch, device=device)
        empty_idx = torch.zeros(0, 0, 0, dtype=torch.long, device=device)
        empty_mask = torch.zeros(0, 0, 0, dtype=torch.bool, device=device)
        return empty_hist, empty_idx, empty_mask

    T = len(histories)
    batch_size = histories[0].shape[0]
    max_len = max((hist.shape[1] for hist in histories), default=0)
    hist_dtype = histories[0].dtype

    history_tensor = torch.zeros(
        T,
        batch_size,
        max_len,
        dim_patch,
        device=device,
        dtype=hist_dtype,
    )
    history_idx_tensor = torch.full(
        (T, batch_size, max_len),
        -1,
        device=device,
        dtype=torch.long,
    )
    history_mask = torch.zeros(
        T,
        batch_size,
        max_len,
        device=device,
        dtype=torch.bool,
    )

    for t, (hist_t, idx_t) in enumerate(zip(histories, history_indices)):
        length = hist_t.shape[1]
        if length == 0:
            continue
        history_tensor[t, :, :length] = hist_t.to(device)
        history_idx_tensor[t, :, :length] = idx_t.to(device=device, dtype=torch.long)
        if history_masks_list is not None and t < len(history_masks_list):
            mask_t = history_masks_list[t].to(device=device, dtype=torch.bool)
            history_mask[t, :, :length] = mask_t
        else:
            history_mask[t, :, :length] = True

    return history_tensor, history_idx_tensor, history_mask


def render_policy_rollout(
    policy: PointerPlanner,
    generator: torch.nn.Module,
    labels: Tensor,
    *,
    sample_mode: str = "greedy",
    log_attention: bool = False,
    latent: bool = False,
    vae: Optional[AutoencoderKL] = None,
    vae_scale_factor: float = 1.0,
    online_encoding: bool = False,
    given_sudoku_numbers: Optional[int] = None,
    givens_batch: Optional[Tuple[Tensor, Optional[Tensor]]] = None,
) -> Tuple[
    Tensor,
    Optional[Tensor],
    Optional[Dict[str, Dict[str, Any]]],
    Optional[Dict[str, Tensor]],
]:
    combo = CombinedGenerator(planner=policy, generator=generator)
    device = combo.device
    labels = labels.to(device=device, dtype=torch.long)
    batch_size = labels.shape[0]

    if latent and vae is None:
        raise ValueError("latent rollouts require a VAE for decoding visualizations.")

    was_policy_train = policy.training
    was_generator_train = generator.training
    policy.eval()
    generator.eval()

    def _convert_for_display(image_tensor: Tensor) -> Tensor:
        if latent:
            assert vae is not None
            return decode(vae, image_tensor, output_range="unit").clamp(0.0, 1.0)
        return image_tensor.clamp(0.0, 1.0)

    def _prepare_prefill_state() -> Tuple[
        Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]],
        Optional[Tensor],
    ]:
        if not given_sudoku_numbers or givens_batch is None:
            return None, None

        givens_images, _ = givens_batch
        if givens_images is None:
            return None, None

        images_src = givens_images
        if images_src.size(0) < batch_size:
            repeats = math.ceil(batch_size / max(images_src.size(0), 1))
            images_src = images_src.repeat(repeats, 1, 1, 1)
        images_src = images_src[:batch_size]

        return build_prefill_state(
            combo,
            images=images_src,
            given_numbers=given_sudoku_numbers,
            online_encoding=online_encoding,
            vae=vae,
            vae_scale_factor=vae_scale_factor,
            condition=labels,
            include_canvas=True,
        )

    prefill_state, prefill_canvas = _prepare_prefill_state()
    rollout_given_mask: Optional[Tensor] = None
    rollout_solution_digits: Optional[Tensor] = None
    if prefill_state is not None:
        rollout_given_mask = prefill_state[3].logical_not()
    if givens_batch is not None:
        _, givens_digits = givens_batch
        if torch.is_tensor(givens_digits) and givens_digits.dim() >= 2:
            digits_src = givens_digits
            if digits_src.size(0) < batch_size:
                repeats = math.ceil(batch_size / max(digits_src.size(0), 1))
                digits_src = digits_src.repeat(repeats, *([1] * (digits_src.dim() - 1)))
            rollout_solution_digits = digits_src[:batch_size].to(
                device=device, dtype=torch.long
            )

    with torch.no_grad():
        images, _, steps, attention_records = combo.sample(
            batch_size=batch_size,
            condition=labels,
            greedy=(sample_mode == "greedy"),
            return_state=False,
            record_steps=True,
            log_attention=log_attention,
            initial_state=prefill_state,
        )

    if was_policy_train:
        policy.train()
    if was_generator_train:
        generator.train()

    frame_stack: Optional[Tensor] = None
    rollout_viz: Optional[Dict[str, Tensor]] = None
    if steps:
        if prefill_canvas is not None:
            generated_patches = prefill_canvas.clone()
        else:
            generated_patches = (
                torch.ones(
                    batch_size,
                    combo.num_patches,
                    combo.dim_patch,
                    device=device,
                    dtype=combo.dtype,
                )
                * 0.5
            )
        if prefill_state is not None:
            available_mask = prefill_state[3].to(device=device, dtype=torch.bool).clone()
        else:
            available_mask = torch.ones(
                batch_size,
                combo.num_patches,
                device=device,
                dtype=torch.bool,
            )
        frames: List[Tensor] = []
        rollout_frames: List[Tensor] = []
        rollout_probs: List[Tensor] = []
        rollout_available_masks: List[Tensor] = []
        rollout_actions: List[Tensor] = []
        batch_indices = torch.arange(batch_size, device=device)
        for indices, patches, dist in steps:
            rollout_canvas = combo.generator.unpatchify(
                generated_patches,
                combo.patch_size,
                combo.height,
                combo.width,
            )
            rollout_vis_frame = _convert_for_display(rollout_canvas)
            rollout_frames.append(rollout_vis_frame.detach().cpu())
            rollout_probs.append(dist.probs.detach().cpu())
            rollout_available_masks.append(available_mask.detach().cpu())
            rollout_actions.append(indices.squeeze(-1).detach().cpu())

            flat_idx = indices.squeeze(-1)
            generated_patches[batch_indices, flat_idx] = patches.squeeze(1)
            available_mask[batch_indices, flat_idx] = False
            frame = combo.generator.unpatchify(
                generated_patches,
                combo.patch_size,
                combo.height,
                combo.width,
            )
            vis_frame = _convert_for_display(frame)
            frames.append(vis_frame.detach().cpu())
        if frames:
            frame_stack = torch.stack(frames, dim=0)
        if rollout_frames:
            rollout_viz = {
                "partial_frames": torch.stack(rollout_frames, dim=0),
                "policy_probs": torch.stack(rollout_probs, dim=0),
                "available_masks": torch.stack(rollout_available_masks, dim=0),
                "actions": torch.stack(rollout_actions, dim=0),
            }
            if rollout_given_mask is not None:
                rollout_viz["given_mask"] = rollout_given_mask.detach().cpu()
            if rollout_solution_digits is not None:
                rollout_viz["solution_digits"] = rollout_solution_digits.detach().cpu()

    images = _convert_for_display(images).detach().cpu()
    return images, frame_stack, attention_records, rollout_viz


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


def _figure_to_image_tensor(fig: plt.Figure) -> Tensor:
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(
        height, width, 4
    )
    rgb = torch.from_numpy(rgba[..., :3].copy()).permute(2, 0, 1).to(torch.float32)
    return rgb / 255.0


def _draw_sudoku_axes_grid(
    ax: Any,
    grid_side: int,
    *,
    image_height: int,
    image_width: int,
) -> None:
    cell_h = float(image_height) / float(grid_side)
    cell_w = float(image_width) / float(grid_side)

    minor_x = -0.5 + np.arange(grid_side + 1, dtype=np.float32) * cell_w
    minor_y = -0.5 + np.arange(grid_side + 1, dtype=np.float32) * cell_h
    ax.set_xticks(minor_x, minor=True)
    ax.set_yticks(minor_y, minor=True)
    ax.grid(which="minor", color="black", linestyle="-", linewidth=1.0)
    if grid_side % 3 == 0:
        major_step = 3 if grid_side == 9 else max(1, grid_side // 3)
        major_cells = np.arange(0, grid_side + 1, major_step, dtype=np.float32)
        ax.set_xticks(-0.5 + major_cells * cell_w, minor=False)
        ax.set_yticks(-0.5 + major_cells * cell_h, minor=False)
        ax.grid(which="major", color="black", linestyle="-", linewidth=2.0)
    ax.set_xlim(-0.5, image_width - 0.5)
    ax.set_ylim(image_height - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def _build_rollout_composite_frame(
    partial_frame: Tensor,
    policy_probs: Tensor,
    available_mask: Tensor,
    *,
    action_idx: int,
    step_idx: int,
    grid_side: int,
    given_mask: Optional[Tensor] = None,
    solution_digits: Optional[Tensor] = None,
    sudoku_evaluator: Optional[Any] = None,
) -> Tensor:
    def _get_sudoku_evaluator_device(evaluator: Any) -> torch.device:
        if getattr(evaluator, "uses_latent_classifier", False):
            if getattr(evaluator, "latent_vae", None) is not None:
                return next(evaluator.latent_vae.parameters()).device
            if getattr(evaluator, "latent_classifier", None) is not None:
                return next(evaluator.latent_classifier.parameters()).device
        if getattr(evaluator, "classifier", None) is not None:
            return next(evaluator.classifier.parameters()).device
        return torch.device("cpu")

    def _compute_violation_highlight_mask() -> Optional[Tensor]:
        if sudoku_evaluator is None:
            return None
        try:
            sample = frame[:1].unsqueeze(0).to(torch.float32).clamp(0.0, 1.0)
            eval_device = _get_sudoku_evaluator_device(sudoku_evaluator)
            pred_digits = sudoku_evaluator.classify_digits(sample.to(eval_device)).to(
                "cpu", dtype=torch.long
            )
            observed_mask = (~available).view(1, grid_side, grid_side)
            highlight = torch.zeros(
                grid_side, grid_side, dtype=torch.bool, device=pred_digits.device
            )
            distance_fn = getattr(sudoku_evaluator, "_sudoku_distance_and_mask", None)
            if callable(distance_fn):
                _, invalid_mask, _ = distance_fn(
                    pred_digits - 1, pred_mask=observed_mask.to(pred_digits.device)
                )
                highlight = invalid_mask.squeeze(0).to(torch.bool)

            if given_mask is not None and solution_digits is not None:
                given_grid = given_mask.detach().cpu().view(grid_side, grid_side).to(torch.bool)
                pred_grid = pred_digits.squeeze(0).detach().cpu()
                solution_grid = solution_digits.detach().cpu()
                if solution_grid.ndim == 1:
                    solution_grid = solution_grid.view(grid_side, grid_side)
                wrong_given = given_grid & (pred_grid != solution_grid.to(pred_grid.dtype))
                highlight = highlight.to("cpu") | wrong_given
            return highlight.to("cpu")
        except Exception:
            return None

    frame = partial_frame.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    if frame.ndim != 3:
        raise ValueError("Expected partial_frame with shape (C, H, W).")
    if frame.shape[0] == 1:
        frame_rgb = frame.repeat(3, 1, 1)
    else:
        frame_rgb = frame[:3]
    frame_np = frame_rgb.permute(1, 2, 0).numpy()
    img_h, img_w = int(frame_np.shape[0]), int(frame_np.shape[1])
    cell_h = float(img_h) / float(grid_side)
    cell_w = float(img_w) / float(grid_side)

    probs = policy_probs.detach().cpu().to(torch.float32)
    available = available_mask.detach().cpu().to(torch.bool)
    if probs.ndim != 1 or available.ndim != 1:
        raise ValueError("Expected per-step policy probs/mask with shape (N,).")
    if probs.numel() != available.numel():
        raise ValueError("Policy probs and available mask size mismatch.")

    probs_grid = probs.view(grid_side, grid_side).numpy()
    available_grid = available.view(grid_side, grid_side).numpy()
    vmax = float(probs.max().item()) if probs.numel() > 0 else 1.0
    if available.any():
        vmax = float(probs[available].max().item())
    vmax = max(vmax, 1e-8)

    cmap_obj = plt.cm.get_cmap("YlOrRd")
    norm = Normalize(vmin=0.0, vmax=vmax)
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 4.6), dpi=140)
    ax.imshow(frame_np, interpolation="nearest")
    ax.set_facecolor("white")

    # Overlay policy probabilities only on not-yet-generated cells so decoded noise is hidden.
    for row in range(grid_side):
        for col in range(grid_side):
            if not available_grid[row, col]:
                continue
            value = float(probs_grid[row, col])
            color = cmap_obj(norm(value))
            ax.add_patch(
                Rectangle(
                    (col * cell_w - 0.5, row * cell_h - 0.5),
                    cell_w,
                    cell_h,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.95,
                )
            )

    generated_count = int((~available).sum().item())
    total_count = int(available.numel())
    _draw_sudoku_axes_grid(
        ax,
        grid_side=grid_side,
        image_height=img_h,
        image_width=img_w,
    )

    violation_mask = _compute_violation_highlight_mask()
    if violation_mask is not None:
        rows, cols = torch.nonzero(violation_mask, as_tuple=True)
        for row, col in zip(rows.tolist(), cols.tolist()):
            ax.add_patch(
                Rectangle(
                    (col * cell_w - 0.5, row * cell_h - 0.5),
                    cell_w,
                    cell_h,
                    fill=False,
                    edgecolor="red",
                    linewidth=2.4,
                )
            )

    row = int(action_idx // grid_side)
    col = int(action_idx % grid_side)
    ax.add_patch(
        Rectangle(
            (col * cell_w - 0.5, row * cell_h - 0.5),
            cell_w,
            cell_h,
            fill=False,
            edgecolor="deepskyblue",
            linewidth=2.5,
        )
    )
    ax.set_title(
        (
            f"Step {step_idx:02d} | generated {generated_count}/{total_count} | "
            f"action ({row}, {col})"
        ),
        fontsize=10,
    )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Policy prob (unfilled cells)", fontsize=8)

    fig.tight_layout()
    composite = _figure_to_image_tensor(fig)
    plt.close(fig)
    return composite


def build_rollout_policy_sequence_artifacts(
    rollout_viz: Optional[Dict[str, Tensor]],
    *,
    sample_idx: int,
    grid_side: int,
    max_steps: int = 0,
    include_table: bool = True,
    sudoku_evaluator: Optional[Any] = None,
    highlight_rule_violations: bool = False,
) -> Tuple[Optional[Tensor], Optional[Any]]:
    if rollout_viz is None:
        return None, None

    partial_frames = rollout_viz.get("partial_frames")
    policy_probs = rollout_viz.get("policy_probs")
    available_masks = rollout_viz.get("available_masks")
    actions = rollout_viz.get("actions")
    given_masks = rollout_viz.get("given_mask")
    solution_digits_all = rollout_viz.get("solution_digits")
    if (
        partial_frames is None
        or policy_probs is None
        or available_masks is None
        or actions is None
    ):
        return None, None
    if partial_frames.shape[0] == 0 or sample_idx >= partial_frames.shape[1]:
        return None, None

    total_steps = int(partial_frames.shape[0])
    if max_steps > 0:
        total_steps = min(total_steps, int(max_steps))

    table = (
        wandb.Table(columns=["step", "chosen_cell", "composite"])
        if include_table
        else None
    )
    composite_frames: List[Tensor] = []
    for step_idx in range(total_steps):
        action_idx = int(actions[step_idx, sample_idx].item())
        given_mask_sample = (
            given_masks[sample_idx]
            if given_masks is not None and sample_idx < given_masks.shape[0]
            else None
        )
        solution_digits_sample = (
            solution_digits_all[sample_idx]
            if solution_digits_all is not None and sample_idx < solution_digits_all.shape[0]
            else None
        )
        frame = _build_rollout_composite_frame(
            partial_frame=partial_frames[step_idx, sample_idx],
            policy_probs=policy_probs[step_idx, sample_idx],
            available_mask=available_masks[step_idx, sample_idx],
            action_idx=action_idx,
            step_idx=step_idx,
            grid_side=grid_side,
            given_mask=given_mask_sample,
            solution_digits=solution_digits_sample,
            sudoku_evaluator=sudoku_evaluator if highlight_rule_violations else None,
        )
        composite_frames.append(frame)
        if table is not None:
            row = int(action_idx // grid_side)
            col = int(action_idx % grid_side)
            table.add_data(
                step_idx,
                f"({row}, {col})",
                wandb.Image(frame, caption=f"step {step_idx:02d}"),
            )

    if not composite_frames:
        return None, table
    return torch.stack(composite_frames, dim=0), table


def _cohens_d(sample_a: Tensor, sample_b: Tensor) -> Optional[float]:
    a = sample_a.reshape(-1).to(dtype=torch.float32)
    b = sample_b.reshape(-1).to(dtype=torch.float32)
    n_a = int(a.numel())
    n_b = int(b.numel())
    if n_a < 2 or n_b < 2:
        return None

    mean_diff = a.mean() - b.mean()
    pooled_var = (
        (n_a - 1) * a.var(unbiased=True) + (n_b - 1) * b.var(unbiased=True)
    ) / float(n_a + n_b - 2)
    if (not torch.isfinite(pooled_var)) or pooled_var <= 0:
        return None

    return float((mean_diff / pooled_var.sqrt()).item())


@torch.no_grad()
def _compute_final_sudoku_l1(
    trajectory: Dict[str, Any],
    env: Environment,
) -> Optional[Tensor]:
    if not getattr(env, "sudoku_mode", False):
        return None

    history = trajectory.get("history_full")
    history_idx = trajectory.get("history_idx_full")
    if history is None or history_idx is None:
        return None
    history_mask = trajectory.get("history_mask_full")

    canvas = env.generator.scatter_to_canonical(
        history,
        history_idx,
        mask=history_mask,
    )
    canvas = env.generator.unpatchify(
        canvas,
        env.generator.patch_size,
        env.image_size,
        env.image_size,
    )

    evaluator = getattr(env, "sudoku_evaluator", None)
    if evaluator is None:
        classifier_path = env.config.get(
            "classifier_path",
            "pretrained_models/classifiers/mnist_classifier.pth",
        )
        evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
            classifier_path,
            device=env.device,
        )
        env.sudoku_evaluator = evaluator

    if getattr(evaluator, "uses_latent_classifier", False):
        pred_digits = evaluator.classify_latents(canvas)
    else:
        if env.vae is None:
            return None
        latents = canvas
        scale = getattr(env.vae, "scale_factor", None)
        if scale is not None:
            latents = latents / scale
        decoded = env.vae.decode(latents)
        decoded = decoded.add(1).div(2).clamp(0, 1)
        pred_digits = evaluator.classify_digits(decoded)

    _, _, l1 = evaluator.is_valid_sudoku_with_mask(pred_digits)
    return l1.detach()


def _normalize_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    normalized: Dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                value = value.item()
            else:
                continue
        try:
            normalized[key] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


def setup_wandb(
    logging_cfg: Optional[DictConfig], resolved_cfg: Dict[str, Any]
) -> Optional[WandbRun]:
    if logging_cfg is None:
        return None

    init_kwargs: Dict[str, Any] = {}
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


class CheckpointManager:
    def __init__(self, cfg: Optional[DictConfig]) -> None:
        self.enabled = bool(cfg and cfg.get("enabled", True))
        if not self.enabled:
            return

        dir_cfg = cfg.get("dir", "checkpoints")
        self.directory = Path(to_absolute_path(str(dir_cfg))).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

        self.interval = int(cfg.get("interval", 0))
        self.keep_last = max(0, int(cfg.get("keep_last", 0)))
        self.save_best = bool(cfg.get("save_best", False))
        self.best_metric = cfg.get("best_metric", None)
        self.best_mode = str(cfg.get("best_mode", "max")).lower()
        if self.best_mode not in {"max", "min"}:
            raise ValueError("checkpoint.best_mode must be 'max' or 'min'.")
        # avoid name collision with the `save_final` method
        self.save_final_flag = bool(cfg.get("save_final", True))

        self._saved_paths: List[Path] = []
        self._best_value: Optional[float] = None
        self._best_path: Optional[Path] = None

    def save_step(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        if not self.enabled:
            return

        normalized_metrics = _normalize_metrics(metrics)
        payload: Optional[Dict[str, Any]] = None

        if self.interval > 0 and step % self.interval == 0:
            payload = payload_fn()
            path = self.directory / f"checkpoint_step_{step:06d}.pt"
            self._save(path, payload, normalized_metrics)
            self._saved_paths.append(path)
            self._prune_old()

        self._maybe_save_best(step, payload_fn, payload, normalized_metrics)

    def save_final(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        if not (self.enabled and self.save_final_flag):
            return
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics)
        final_path = self.directory / "checkpoint_final.pt"
        self._save(final_path, payload, normalized_metrics)

    def save_to_path(
        self,
        path: Path,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics)
        path = path.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(path, payload, normalized_metrics)

    def _save(
        self,
        path: Path,
        payload: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> None:
        payload_to_save = dict(payload)
        payload_to_save["metrics"] = metrics
        torch.save(payload_to_save, path)

    def _prune_old(self) -> None:
        if self.keep_last <= 0:
            return
        while len(self._saved_paths) > self.keep_last:
            oldest = self._saved_paths.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _maybe_save_best(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        cached_payload: Optional[Dict[str, Any]],
        metrics: Dict[str, float],
    ) -> None:
        if not (self.enabled and self.save_best and self.best_metric):
            return
        if self.best_metric not in metrics:
            return

        current_value = metrics[self.best_metric]
        if self._best_value is None:
            is_better = True
        elif self.best_mode == "max":
            is_better = current_value > self._best_value
        else:
            is_better = current_value < self._best_value

        if not is_better:
            return

        self._best_value = current_value
        payload = cached_payload if cached_payload is not None else payload_fn()
        best_path = self.directory / "checkpoint_best.pt"
        self._save(best_path, payload, metrics)
        self._best_path = best_path


def collect_episode(
    env: Environment,
    policy: PointerPlanner,
    device: torch.device,
    given_ratio: float | Tensor = 0.0,
    group_size: int = 1,
    *,
    policy_amp_context: Callable[[], Any] | None = None,
    generator_amp_context: Callable[[], Any] | None = None,
    store_step_states: bool = True,
    fast_rollout: bool = False,
) -> Dict[str, Any]:

    # Reset environment
    state = env.reset(given_ratio=given_ratio, group_size=group_size)
    init_state = {
        "history": state["history"].detach().clone(),
        "history_latent": state["history_latent"].detach().clone(),
        "history_idx": state["history_idx"].detach().clone(),
        "history_mask": (
            state["history_mask"].detach().clone()
            if state.get("history_mask") is not None
            else None
        ),
        "mask": state["mask"].detach().clone(),
        "condition": (
            state["condition"].detach().clone()
            if state.get("condition") is not None
            else None
        ),
        "gt_patches": state["gt_patches"],
        "gt_image": state["gt_image"].detach().clone(),
        "gt": (
            state["gt"].detach().clone()
            if state.get("gt") is not None and torch.is_tensor(state.get("gt"))
            else state["gt_image"].detach().clone()
        ),
        "gt_digits": state.get("gt_digits"),
        "given_mask": state.get("given_mask"),
        "valid": state.get("valid"),
        "done_mask": state.get("done_mask"),
        "log_prob_noise_by_index": state.get("log_prob_noise_by_index"),
    }
    policy_cache = None
    init_cache = getattr(policy, "init_kv_cache", None)
    if callable(init_cache):
        policy_cache = init_cache()
    policy_context_factory = policy_amp_context or nullcontext
    generator_context_factory = generator_amp_context or nullcontext
    disable_policy_cache = False

    # trajectory storage
    histories: List[Tensor] = []
    history_indices: List[Tensor] = []
    history_masks: List[Tensor] = []
    masks: List[Tensor] = []
    active_masks: List[Tensor] = []
    conditions: List[Tensor] = []
    actions: List[Tensor] = []
    log_probs: List[Tensor] = []
    rewards: List[Tensor] = []
    dones: List[Tensor] = []
    valids: List[Tensor] = []
    log_prob_sample_vars: List[Tensor] = []
    log_prob_mean_vars: List[Tensor] = []

    given_mask = state.get("given_mask")
    if torch.is_tensor(given_mask) and given_mask.ndim == 2:
        start_t_per_sample = given_mask.to(torch.long).sum(dim=1)
    elif torch.is_tensor(getattr(env, "given_ratio", None)):
        start_t_per_sample = (
            getattr(env, "given_ratio").to(device=device, dtype=torch.float32)
            * float(env.seq_len)
        ).to(torch.long)
    else:
        start_t_per_sample = torch.zeros(
            state["mask"].shape[0], device=device, dtype=torch.long
        )
    start_t = int(start_t_per_sample.min().item()) if start_t_per_sample.numel() > 0 else 0

    for t in range(env.seq_len):
        history = state["history"]  # (B, t, dim_patch)
        history_idx = state["history_idx"]  # (B, t)
        mask = state["mask"]  # (B, N)
        condition = state.get("condition")  # (B,) or None
        history_mask = state.get("history_mask")
        done_mask = state.get("done_mask")
        if done_mask is None:
            done_mask = torch.zeros(
                history.shape[0], device=history.device, dtype=torch.bool
            )
        if bool(done_mask.all()) and len(actions) > 0:
            break
        active_mask = ~done_mask
        policy_mask = _ensure_policy_candidate_mask(mask, done_mask)
        if (not disable_policy_cache) and policy_cache is not None:
            prefix_rows = _prefix_history_rows(history_mask)
            if prefix_rows is not None and not bool(prefix_rows.all()):
                # Mixed given-ratio batches can create non-prefix history masks.
                # Disable incremental cache to avoid cache/sequence drift.
                disable_policy_cache = True
                policy_cache = None

        # cache pre-action state for GRPO update (detach/clone to avoid later mutation)
        if store_step_states:
            histories.append(history.detach().clone())
            history_indices.append(history_idx.detach().clone())
        masks.append(mask.detach().clone())
        active_masks.append(active_mask.detach().clone())
        if store_step_states and history_mask is not None:
            history_masks.append(history_mask.detach().clone())
        if store_step_states and condition is not None:
            conditions.append(condition.detach().clone())

        with policy_context_factory():
            policy_out = policy(
                history,
                history_idx,
                policy_mask,
                condition,
                cache=policy_cache,
            )

        if isinstance(policy_out, tuple):
            dist = policy_out[0]
        else:
            dist = policy_out
        action = dist.sample()  # (B, dim_patch)
        log_prob = dist.log_prob(action)  # (B,)

        with generator_context_factory():
            next_state, reward, done, _ = env.step(state, action, t, fast_rollout=fast_rollout)
        step_log_prob_sample_var = next_state.get("log_prob_sample_var")
        if step_log_prob_sample_var is not None:
            log_prob_sample_vars.append(step_log_prob_sample_var.detach())
            step_log_prob_mean_var = next_state.get("log_prob_mean_var")
            if step_log_prob_mean_var is not None:
                log_prob_mean_vars.append(step_log_prob_mean_var.detach())

        actions.append(action.detach())
        log_probs.append(log_prob.detach())
        rewards.append(reward.detach())
        dones.append(next_state["done_mask"].detach())
        valids.append(next_state["valid"].detach())

        state = next_state

    trajectory = {
        "masks": masks,
        "active": torch.stack(active_masks),  # (T, B) active before each action
        "actions": torch.stack(actions),  # (T, B)
        "log_probs": torch.stack(log_probs),  # (T, B)
        "rewards": torch.stack(rewards),  # (T, B)
        "dones": torch.stack(dones),  # (T, B) per-sample termination mask
        "valids": torch.stack(valids),  # (T, B) validity after each action
        "init_state": init_state,
    }
    if store_step_states:
        trajectory["histories"] = histories
        trajectory["history_idx"] = history_indices
        trajectory["history_masks"] = history_masks
    if log_prob_sample_vars:
        trajectory["log_prob_sample_var"] = torch.stack(log_prob_sample_vars)
    if log_prob_mean_vars:
        trajectory["log_prob_mean_var"] = torch.stack(log_prob_mean_vars)
    if store_step_states and conditions:
        trajectory["conditions"] = torch.stack(conditions)
    final_history = state.get("history")
    final_history_idx = state.get("history_idx")
    final_history_mask = state.get("history_mask")
    if final_history is not None and final_history_idx is not None:
        trajectory["history_full"] = final_history.detach().clone()
        trajectory["history_idx_full"] = final_history_idx.detach().clone()
        if final_history_mask is not None:
            trajectory["history_mask_full"] = final_history_mask.detach().clone()
    final_condition = state.get("condition")
    if final_condition is not None:
        trajectory["condition"] = final_condition.detach().clone()
    trajectory["given_ratio"] = env.given_ratio.detach().clone()
    final_valid = state.get("valid")
    if final_valid is not None:
        trajectory["final_valid"] = final_valid.detach().clone()
    final_l1 = state.get("final_l1")
    if final_l1 is not None:
        trajectory["final_l1"] = final_l1.detach().clone()
    accumulated_log_probs = state.get("accumulated_log_probs")
    if accumulated_log_probs is not None:
        trajectory["accumulated_log_probs"] = accumulated_log_probs.detach().clone()
    trajectory["start_t"] = start_t
    trajectory["start_t_per_sample"] = start_t_per_sample.detach().clone()
    diffusion_reward_mode = getattr(env, "diffusion_reward_mode", "per_step")
    if diffusion_reward_mode == "post_episode" and env.diffusion_reward:
        history_full = trajectory.get("history_full")
        history_idx_full = trajectory.get("history_idx_full")
        if history_full is not None and history_idx_full is not None:
            history_mask_full = trajectory.get("history_mask_full")
            condition_full = trajectory.get("condition")
            gt_patches = trajectory["init_state"]["gt_patches"]
            safe_query_idx = history_idx_full.clamp(min=0)
            dim_patch = gt_patches.shape[-1]
            target = torch.gather(
                gt_patches,
                dim=1,
                index=safe_query_idx.unsqueeze(-1).expand(-1, -1, dim_patch),
            )
            if history_mask_full is None:
                loss_mask = torch.ones_like(history_idx_full, dtype=torch.bool)
            else:
                loss_mask = history_mask_full.to(dtype=torch.bool)
            rollout_start_per_sample = trajectory.get("start_t_per_sample")
            if rollout_start_per_sample is None:
                rollout_start_per_sample = torch.full(
                    (loss_mask.shape[0],),
                    int(trajectory.get("start_t", 0)),
                    device=loss_mask.device,
                    dtype=torch.long,
                )
            else:
                rollout_start_per_sample = rollout_start_per_sample.to(
                    device=loss_mask.device, dtype=torch.long
                )
            given_prefix_mask = (
                torch.arange(loss_mask.shape[1], device=loss_mask.device)
                .unsqueeze(0)
                .lt(rollout_start_per_sample.unsqueeze(1))
            )
            loss_mask = loss_mask & ~given_prefix_mask
            batch_chunk = int(
                env.config["reward"].get("diffusion_reward_batch_chunk", 0)
            )
            if batch_chunk <= 0 or batch_chunk >= history_full.shape[0]:
                diffusion_loss_seq = env.generator.train_step(
                    history=history_full,
                    history_idx=history_idx_full,
                    query_idx=safe_query_idx,
                    condition=condition_full,
                    target=target,
                    deterministic_loss=True,
                    history_mask=history_mask_full,
                    return_per_step=True,
                    loss_mask=loss_mask,
                )
            else:
                diffusion_loss_seq = torch.zeros(
                    history_full.shape[0],
                    history_full.shape[1],
                    device=history_full.device,
                    dtype=target.dtype,
                )
                for start in range(0, history_full.shape[0], batch_chunk):
                    end = min(start + batch_chunk, history_full.shape[0])
                    slice_obj = slice(start, end)
                    diffusion_loss_seq[slice_obj] = env.generator.train_step(
                        history=history_full[slice_obj],
                        history_idx=history_idx_full[slice_obj],
                        query_idx=safe_query_idx[slice_obj],
                        condition=(
                            condition_full[slice_obj]
                            if condition_full is not None
                            else None
                        ),
                        target=target[slice_obj],
                        deterministic_loss=True,
                        history_mask=(
                            history_mask_full[slice_obj]
                            if history_mask_full is not None
                            else None
                        ),
                        return_per_step=True,
                        loss_mask=loss_mask[slice_obj],
                    )
            total_steps = trajectory["rewards"].shape[0]
            step_offsets = torch.arange(
                total_steps, device=diffusion_loss_seq.device, dtype=torch.long
            ).unsqueeze(0)
            gather_idx = rollout_start_per_sample.unsqueeze(1) + step_offsets
            valid_idx = gather_idx < diffusion_loss_seq.shape[1]
            gather_idx = gather_idx.clamp(max=max(diffusion_loss_seq.shape[1] - 1, 0))
            diffusion_losses = torch.gather(diffusion_loss_seq, 1, gather_idx)
            diffusion_losses = torch.where(
                valid_idx,
                diffusion_losses,
                torch.zeros_like(diffusion_losses),
            )
            diffusion_losses = diffusion_losses.transpose(0, 1)
            active_mask = trajectory.get("active")
            if active_mask is not None:
                diffusion_losses = diffusion_losses * active_mask.to(
                    device=diffusion_losses.device, dtype=diffusion_losses.dtype
                )
            trajectory["rewards"] = (
                trajectory["rewards"]
                - diffusion_losses * env.diffusion_reward_scale
            )
    return trajectory


@torch.no_grad()
def greedy_success_rate(
    env: Environment,
    policy: PointerPlanner,
    *,
    init_state: Dict[str, Any],
    policy_amp_context: Callable[[], Any] | None = None,
    generator_amp_context: Callable[[], Any] | None = None,
) -> float:
    state: Dict[str, Any] = {
        "history": init_state["history"].detach().clone(),
        "history_latent": init_state["history_latent"].detach().clone(),
        "history_idx": init_state["history_idx"].detach().clone(),
        "history_mask": (
            init_state["history_mask"].detach().clone()
            if init_state.get("history_mask") is not None
            else None
        ),
        "mask": init_state["mask"].detach().clone(),
        "gt_image": init_state["gt_image"].detach().clone(),
        "gt": init_state["gt"].detach().clone(),
        "gt_patches": init_state["gt_patches"],
        "condition": init_state.get("condition"),
        "gt_digits": init_state.get("gt_digits"),
        "given_mask": init_state.get("given_mask"),
        "valid": (
            init_state["valid"].detach().clone()
            if init_state.get("valid") is not None
            else torch.ones(init_state["mask"].shape[0], device=init_state["mask"].device)
        ),
        "done_mask": (
            init_state["done_mask"].detach().clone()
            if init_state.get("done_mask") is not None
            else torch.zeros(init_state["mask"].shape[0], device=init_state["mask"].device, dtype=torch.bool)
        ),
        "kv_cache": env.generator.init_kv_cache(),
    }

    policy_cache = None
    init_cache = getattr(policy, "init_kv_cache", None)
    if callable(init_cache):
        policy_cache = init_cache()
    policy_context_factory = policy_amp_context or nullcontext
    generator_context_factory = generator_amp_context or nullcontext
    disable_policy_cache = False

    was_training = policy.training
    policy.eval()
    try:
        for t in range(int(env.seq_len)):
            done_mask = state.get("done_mask")
            if done_mask is None:
                done_mask = torch.zeros(
                    state["mask"].shape[0],
                    device=state["mask"].device,
                    dtype=torch.bool,
                )
            if bool(done_mask.all()):
                break
            history = state["history"]
            history_idx = state["history_idx"]
            mask = state["mask"]
            policy_mask = _ensure_policy_candidate_mask(mask, done_mask)
            condition = state.get("condition")
            history_mask = state.get("history_mask")
            if (not disable_policy_cache) and policy_cache is not None:
                prefix_rows = _prefix_history_rows(history_mask)
                if prefix_rows is not None and not bool(prefix_rows.all()):
                    disable_policy_cache = True
                    policy_cache = None

            with policy_context_factory():
                policy_out = policy(
                    history,
                    history_idx,
                    policy_mask,
                    condition,
                    cache=policy_cache,
                    history_mask=history_mask,
                )
            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
            action = torch.argmax(dist.logits, dim=-1)
            with generator_context_factory():
                next_state, _, _, _ = env.step(state, action, t)
            state = next_state
    finally:
        if was_training:
            policy.train()

    final_valid = state.get("valid")
    if final_valid is None:
        return float("nan")
    return final_valid.to(torch.float32).mean().item()


def _compare_cache_vs_sequence_logprobs(
    policy: PointerPlanner,
    trajectory: Dict[str, Any],
    seq_logprobs: Tensor,
    actions: Tensor,
    active_mask: Tensor,
    condition: Optional[Tensor],
    candidate_masks: Optional[Tensor],
    *,
    max_steps: int = 0,
    max_batch: int = 0,
) -> Dict[str, float]:
    base_policy = policy.module if hasattr(policy, "module") else policy
    init_kv_cache = getattr(base_policy, "init_kv_cache", None)
    if not callable(init_kv_cache):
        return {}

    histories = trajectory.get("histories")
    history_idx = trajectory.get("history_idx")
    masks = trajectory.get("masks")
    if not histories or not history_idx or not masks:
        return {}

    device = seq_logprobs.device
    total_steps = min(len(histories), seq_logprobs.shape[0])
    total_batch = seq_logprobs.shape[1]
    steps = min(max_steps, total_steps) if max_steps > 0 else total_steps
    batch = min(max_batch, total_batch) if max_batch > 0 else total_batch

    history_masks_list = trajectory.get("history_masks") or []
    cache = init_kv_cache()
    prefix_rows_steps: List[Tensor] = []

    if condition is not None:
        condition = condition.to(device=device, dtype=torch.long)
        if condition.dim() >= 1 and condition.size(0) == total_batch:
            condition = condition[:batch]

    cache_logits: List[Tensor] = []
    with torch.no_grad():
        for t in range(steps):
            history_t = histories[t][:batch].to(device=device)
            history_idx_t = history_idx[t][:batch].to(device=device, dtype=torch.long)
            mask_t = masks[t][:batch].to(device=device, dtype=torch.bool)
            done_t = ~active_mask[:steps, :batch][t].to(device=device, dtype=torch.bool)
            policy_mask_t = _ensure_policy_candidate_mask(mask_t, done_t)
            if t < len(history_masks_list):
                history_mask_t = history_masks_list[t][:batch].to(
                    device=device, dtype=torch.bool
                )
            else:
                history_mask_t = None
            prefix_rows_t = _prefix_history_rows(history_mask_t)
            if prefix_rows_t is None:
                prefix_rows_t = torch.ones(batch, device=device, dtype=torch.bool)
            prefix_rows_steps.append(prefix_rows_t)

            policy_out = base_policy(
                history_t,
                history_idx_t,
                policy_mask_t,
                condition,
                history_mask=history_mask_t,
                cache=cache,
            )
            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
            cache_logits.append(dist.logits)

    if not cache_logits:
        return {}

    cache_logits_tensor = torch.stack(cache_logits, dim=0)
    prefix_rows_tensor = torch.stack(prefix_rows_steps, dim=0)
    seq_logprobs_slice = seq_logprobs[:steps, :batch]
    if cache_logits_tensor.shape != seq_logprobs_slice.shape:
        return {}

    cache_logprobs_tensor = torch.log_softmax(cache_logits_tensor, dim=-1)

    diff = (cache_logprobs_tensor - seq_logprobs_slice).abs()
    active_slice = active_mask[:steps, :batch] & prefix_rows_tensor
    candidate_slice = (
        candidate_masks[:steps, :batch] if candidate_masks is not None else None
    )
    active_flat = active_slice.reshape(-1)
    diff_flat = diff.reshape(-1, diff.shape[-1])
    if candidate_slice is not None:
        valid_token_mask = candidate_slice.reshape(-1, candidate_slice.shape[-1])
        valid_flat = active_flat.unsqueeze(-1) & valid_token_mask
    else:
        valid_flat = active_flat.unsqueeze(-1)

    metrics: Dict[str, float] = {}
    if valid_flat.any():
        diff_active = diff_flat[valid_flat]
        metrics["cache_seq_logprob_abs_mean"] = float(diff_active.mean().item())
        metrics["cache_seq_logprob_abs_max"] = float(diff_active.max().item())

    actions_slice = actions[:steps, :batch]
    cache_action = cache_logprobs_tensor.gather(
        -1, actions_slice.unsqueeze(-1)
    ).squeeze(-1)
    seq_action = seq_logprobs_slice.gather(
        -1, actions_slice.unsqueeze(-1)
    ).squeeze(-1)
    action_diff = (cache_action - seq_action).abs()
    if active_slice.any():
        action_diff_active = action_diff[active_slice]
        metrics["cache_seq_action_logprob_abs_mean"] = float(
            action_diff_active.mean().item()
        )
        metrics["cache_seq_action_logprob_abs_max"] = float(
            action_diff_active.max().item()
        )
    metrics["cache_seq_prefix_row_fraction"] = float(
        prefix_rows_tensor.to(dtype=torch.float32).mean().item()
    )

    return metrics


def grpo_update(
    policy: PointerPlanner,
    optimiser: torch.optim.Optimizer,
    trajectory: Dict[str, Any],
    advantages: Tensor,
    grpo_cfg: DictConfig,
    dim_patch: int,
    *,
    policy_amp_context: Callable[[], Any] | None = None,
) -> Dict[str, float]:
    actions: Tensor = trajectory["actions"]  # (T, B)
    old_log_probs: Tensor = trajectory["log_probs"]  # (T, B)
    masks: List[Tensor] = trajectory["masks"]

    T, batch_size = actions.shape
    device = actions.device

    candidate_masks = torch.stack(masks, dim=0).to(device=device, dtype=torch.bool)

    condition = trajectory.get("condition")
    if condition is None:
        conditions_tensor = trajectory.get("conditions")
        if conditions_tensor is not None and conditions_tensor.numel() > 0:
            condition = conditions_tensor[0]
    if condition is not None:
        condition = condition.to(device=device, dtype=torch.long)

    active_mask_tensor: Tensor = trajectory.get("active")
    if active_mask_tensor is None:
        active_mask = torch.ones_like(actions, dtype=torch.bool, device=device)
    else:
        active_mask = active_mask_tensor.to(device=device, dtype=torch.bool)

    clip_coef = float(grpo_cfg.clip_coef)
    ent_coef = float(grpo_cfg.entropy_coef)
    max_grad_norm = float(grpo_cfg.max_grad_norm)
    num_grpo_steps = max(1, int(getattr(grpo_cfg, "grpo_epochs", 1)))

    stats = {
        "policy_loss": 0.0,
        "entropy": 0.0,
        "entropy_raw": 0.0,
        "approx_kl": 0.0,
        "clipfrac": 0.0,
        "grad_norm": 0.0,
        "updates": 0,
    }

    total_active = int(active_mask.sum().item())
    if total_active == 0:
        return stats

    base_policy = policy.module if hasattr(policy, "module") else policy
    history_full = None
    history_idx_full = None
    history_mask_full = None
    histories = None
    history_idx_steps = None
    history_masks_list: List[Tensor] = []
    conditions_steps = None
    init_kv_cache = None
    if hasattr(base_policy, "sequence_logits"):
        history_full = trajectory.get("history_full")
        history_idx_full = trajectory.get("history_idx_full")
        if history_full is None or history_idx_full is None:
            raise ValueError(
                "Trajectory is missing final history for sequence GRPO update."
            )
        history_full = history_full.to(device=device)
        history_idx_full = history_idx_full.to(device=device)
        history_mask_full = trajectory.get("history_mask_full")
        if history_mask_full is not None:
            history_mask_full = history_mask_full.to(device=device)
    else:
        histories = trajectory.get("histories")
        history_idx_steps = trajectory.get("history_idx")
        if not histories or not history_idx_steps:
            raise ValueError(
                "Trajectory is missing per-step histories for GRPO update."
            )
        history_masks_list = trajectory.get("history_masks") or []
        conditions_steps = trajectory.get("conditions")
        init_kv_cache = getattr(base_policy, "init_kv_cache", None)

    def compute_logits() -> Tensor:
        if hasattr(base_policy, "sequence_logits"):
            try:
                logits_seq = policy(
                    history_full,
                    history_idx_full,
                    candidate_masks[-1],
                    condition,
                    history_mask=history_mask_full,
                    return_sequence_logits=True,
                )
            except TypeError as exc:
                if "return_sequence_logits" not in str(exc):
                    raise
                logits_seq = base_policy.sequence_logits(
                    history_full,
                    history_idx_full,
                    condition,
                    history_mask=history_mask_full,
                )
            if logits_seq.ndim != 3:
                raise ValueError("sequence_logits must return (B, T, N) logits.")
            if logits_seq.shape[1] < T:
                raise ValueError(
                    "Sequence logits shorter than action sequence; check history length."
                )
            if logits_seq.shape[1] > T:
                logits_seq = logits_seq[:, -T:]
            return logits_seq.transpose(0, 1)  # (T, B, N)

        cache = init_kv_cache() if callable(init_kv_cache) else None
        logits_steps: List[Tensor] = []
        for t in range(T):
            history_t = histories[t].to(device=device)
            history_idx_t = history_idx_steps[t].to(device=device, dtype=torch.long)
            cand_mask_t = candidate_masks[t].to(device=device, dtype=torch.bool)
            if t < len(history_masks_list):
                history_mask_t = history_masks_list[t].to(
                    device=device, dtype=torch.bool
                )
            else:
                history_mask_t = None
            condition_t = condition
            if conditions_steps is not None and conditions_steps.numel() > 0:
                condition_t = conditions_steps[t].to(device=device, dtype=torch.long)

            policy_out = policy(
                history_t,
                history_idx_t,
                cand_mask_t,
                condition_t,
                history_mask=history_mask_t,
                cache=cache,
            )
            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
            logits_steps.append(dist.logits)
        return torch.stack(logits_steps, dim=0)  # (T, B, N)

    actions_flat = actions.reshape(-1)
    old_log_flat = old_log_probs.reshape(-1).detach()
    adv_flat = advantages.reshape(-1).detach()
    active_mask_flat = active_mask.reshape(-1)
    if not active_mask_flat.any():
        return stats
    old_log = old_log_flat[active_mask_flat]
    adv = adv_flat[active_mask_flat]

    debug_cache_compare = bool(getattr(grpo_cfg, "debug_cache_compare", False))
    debug_steps = int(getattr(grpo_cfg, "debug_cache_compare_steps", 0))
    debug_batch = int(getattr(grpo_cfg, "debug_cache_compare_batch", 0))

    policy_loss_sum = 0.0
    entropy_sum = 0.0
    entropy_raw_sum = 0.0
    grad_norm_sum = 0.0
    approx_kl_last = 0.0
    clipfrac_last = 0.0
    updates_done = 0
    context_factory = policy_amp_context or nullcontext

    for step_idx in range(num_grpo_steps):
        with context_factory():
            logits = compute_logits()
        logits = logits.float()
        if logits.shape[0] != candidate_masks.shape[0]:
            raise ValueError("Candidate masks do not align with sequence logits.")

        mask_fill = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~candidate_masks, mask_fill)

        logits_flat = logits.reshape(-1, logits.shape[-1])
        log_probs_flat = torch.log_softmax(logits_flat, dim=-1)

        if debug_cache_compare and step_idx == 0:
            log_probs_raw = torch.log_softmax(logits, dim=-1)
            stats.update(
                _compare_cache_vs_sequence_logprobs(
                    policy,
                    trajectory,
                    log_probs_raw,
                    actions,
                    active_mask,
                    condition,
                    candidate_masks,
                    max_steps=debug_steps,
                    max_batch=debug_batch,
                )
            )
        logprob_all = log_probs_flat.gather(-1, actions_flat.unsqueeze(-1)).squeeze(-1)
        entropy_all = -(log_probs_flat.exp() * log_probs_flat).sum(dim=-1)
        entropy_all = entropy_all.view(logits.shape[0], logits.shape[1])
        n_valid = candidate_masks.sum(dim=-1).to(dtype=entropy_all.dtype)
        norm = n_valid.log().clamp_min(1e-8)
        entropy_norm = entropy_all / norm
        entropy_mask = active_mask & (n_valid > 1)

        logprob = logprob_all[active_mask_flat]

        ratio = torch.exp(logprob - old_log)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
        policy_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()
        if entropy_mask.any():
            entropy = entropy_norm[entropy_mask].mean()
            entropy_raw = entropy_all[entropy_mask].mean()
        else:
            entropy = torch.zeros((), device=entropy_all.device, dtype=entropy_all.dtype)
            entropy_raw = torch.zeros(
                (), device=entropy_all.device, dtype=entropy_all.dtype
            )

        loss = policy_loss - ent_coef * entropy_raw

        optimiser.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimiser.step()

        with torch.no_grad():
            approx_kl = (old_log - logprob).mean().clamp_min(0.0)
            clip_fraction = (torch.abs(ratio - 1.0) > clip_coef).float().mean()

        policy_loss_sum += policy_loss.item()
        entropy_sum += entropy.item()
        entropy_raw_sum += entropy_raw.item()
        grad_norm_sum += float(grad_norm)
        approx_kl_last = approx_kl.item()
        clipfrac_last = clip_fraction.item()
        updates_done += 1

    if updates_done > 0:
        stats["policy_loss"] = policy_loss_sum / updates_done
        stats["entropy"] = entropy_sum / updates_done
        stats["entropy_raw"] = entropy_raw_sum / updates_done
        stats["approx_kl"] = approx_kl_last
        stats["clipfrac"] = clipfrac_last
        stats["grad_norm"] = grad_norm_sum / updates_done
        stats["updates"] = updates_done
    return stats


def _supports_deterministic_loss(generator: nn.Module) -> bool:
    try:
        signature = inspect.signature(generator.train_step)
    except (TypeError, ValueError):
        return False
    return "deterministic_loss" in signature.parameters


def generator_update(
    generator: nn.Module,
    optimiser: torch.optim.Optimizer,
    trajectory: Dict[str, Any],
    *,
    env: Optional[Environment] = None,
    max_grad_norm: Optional[float] = None,
    generator_amp_context: Callable[[], Any] | None = None,
) -> Dict[str, float]:
    stats = {"generator_loss": 0.0, "updates": 0}
    if optimiser is None:
        return stats

    history_full = trajectory.get("history_full")
    history_idx_full = trajectory.get("history_idx_full")
    if history_full is None or history_idx_full is None:
        return stats

    history_mask_full = trajectory.get("history_mask_full")
    condition_full = trajectory.get("condition")
    init_state = trajectory.get("init_state", {})
    gt_patches = init_state.get("gt_patches")
    if gt_patches is None:
        return stats

    start_t_per_sample = trajectory.get("start_t_per_sample")
    if start_t_per_sample is not None:
        start_t_per_sample = start_t_per_sample.to(device=history_full.device, dtype=torch.long)

    if env is not None:
        group_size = int(getattr(env, "group_size", 1))
        if group_size > 1:
            if history_full.shape[0] % group_size == 0:
                keep = torch.arange(
                    0, history_full.shape[0], group_size, device=history_full.device
                )
                history_full = history_full.index_select(0, keep)
                history_idx_full = history_idx_full.index_select(0, keep)
                if history_mask_full is not None:
                    history_mask_full = history_mask_full.index_select(0, keep)
                if condition_full is not None:
                    condition_full = condition_full.index_select(0, keep)
                gt_patches = gt_patches.index_select(0, keep)
                if start_t_per_sample is not None:
                    start_t_per_sample = start_t_per_sample.index_select(0, keep)
            else:
                print(
                    "[Warning] Generator update batch size is not divisible by "
                    f"group_size={group_size}; skipping group downsampling."
                )

    device = history_full.device
    gt_patches = gt_patches.to(device=device)
    history_idx_full = history_idx_full.to(device=device)
    safe_query_idx = history_idx_full.clamp(min=0)
    dim_patch = gt_patches.shape[-1]
    target = torch.gather(
        gt_patches,
        dim=1,
        index=safe_query_idx.unsqueeze(-1).expand(-1, -1, dim_patch),
    )
    if not torch.isfinite(history_full).all():
        print("[Warning] Generator history contains non-finite values; skipping update.")
        return stats
    if not torch.isfinite(target).all():
        print("[Warning] Generator targets contain non-finite values; skipping update.")
        return stats

    if history_mask_full is None:
        loss_mask = torch.ones_like(history_idx_full, dtype=torch.bool, device=device)
    else:
        loss_mask = history_mask_full.to(device=device, dtype=torch.bool)
    if start_t_per_sample is None:
        start_t_per_sample = torch.full(
            (loss_mask.shape[0],),
            int(trajectory.get("start_t", 0)),
            device=device,
            dtype=torch.long,
        )
    given_prefix_mask = (
        torch.arange(loss_mask.shape[1], device=device)
        .unsqueeze(0)
        .lt(start_t_per_sample.unsqueeze(1))
    )
    loss_mask = loss_mask & ~given_prefix_mask

    train_step_kwargs = dict(
        history=history_full,
        history_idx=history_idx_full,
        query_idx=safe_query_idx,
        condition=condition_full,
        target=target,
        history_mask=history_mask_full,
        return_per_step=True,
        loss_mask=loss_mask,
    )

    base_generator = generator.module if hasattr(generator, "module") else generator
    if _supports_deterministic_loss(base_generator):
        train_step_kwargs["deterministic_loss"] = False
    context_factory = generator_amp_context or nullcontext
    forward_train_kwargs = dict(train_step_kwargs)
    forward_train_kwargs["return_train_loss"] = True
    with context_factory():
        try:
            loss_seq = generator(**forward_train_kwargs)
        except TypeError as exc:
            if "return_train_loss" not in str(exc):
                raise
            loss_seq = base_generator.train_step(**train_step_kwargs)
    loss_seq = loss_seq.float()
    if not torch.isfinite(loss_seq).all():
        print("[Warning] Generator loss sequence is non-finite; skipping update.")
        return stats
    denom = loss_mask.to(dtype=loss_seq.dtype).sum().clamp_min(1.0)
    generator_loss = loss_seq.sum() / denom
    if not torch.isfinite(generator_loss).item():
        print("[Warning] Generator loss is non-finite; skipping update.")
        return stats

    optimiser.zero_grad()
    generator_loss.backward()
    if max_grad_norm is not None and max_grad_norm > 0:
        grad_norm = nn.utils.clip_grad_norm_(generator.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm).item():
            print("[Warning] Generator grad norm is non-finite; skipping update.")
            optimiser.zero_grad(set_to_none=True)
            return stats
    optimiser.step()
    stats["generator_loss"] = float(generator_loss.detach().item())
    stats["updates"] = 1
    return stats


@hydra.main(config_path="config", config_name="policy_train", version_base=None)
def main(cfg: DictConfig) -> None:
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

    dist_timeout_seconds = int(getattr(cfg.trainer, "distributed_timeout_seconds", 7200))
    distributed, rank, world_size, local_rank = setup_distributed(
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

    set_seed(int(cfg.run.seed) + rank)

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
        generator, generator_cfg, generator_ema_state = load_pretrained_generator(
            checkpoint_path,
            device=device,
            freeze=bool(cfg.freeze_generator),
        )
        generator_meta = resolve_model_meta(generator_cfg)
    # overwrite diffusion_batch_mul
    if hasattr(cfg.model, "generator"):
        generator.diffusion_batch_mul = cfg.model.generator.diffusion_batch_mul
    else:
        generator.diffusion_batch_mul = cfg.model.diffusion_batch_mul
    if not cfg.freeze_generator:
        generator.train()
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
    generator_batch_size = int(
        cfg.trainer.get("generator_batch_size", int(cfg.trainer.batch_size))
    )
    generator_dataloader = dataloader
    if generator_batch_size != int(cfg.trainer.batch_size):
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
                batch_size=int(cfg.trainer.batch_size),
                num_workers=int(cfg.dataloader.num_workers),
                split=accuracy_eval_split,
                distributed=False,
            )
        except Exception as exc:  # pragma: no cover - fallback is informational
            print(f"[Eval] Failed to build validation dataloader: {exc}")
            eval_loader = None

    def next_givens_batch(num_items: int) -> Optional[Tuple[Tensor, Optional[Tensor]]]:
        nonlocal qual_data_iter
        if given_sudoku_numbers is None:
            return None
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
    if generator_dataloader is not dataloader:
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
    if given_ratio_cfg is not None:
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
        if not cfg.freeze_generator:
            generator = torch.nn.parallel.DistributedDataParallel(
                generator, device_ids=[local_rank] if device.type == "cuda" else None
            )

    optimiser = torch.optim.Adam(policy.parameters(), lr=float(cfg.grpo.lr))
    if not cfg.freeze_generator:
        optimiser_generator = torch.optim.AdamW(
            generator.parameters(),
            lr=float(cfg.optim.lr),
            weight_decay=float(cfg.optim.weight_decay),
            betas=cfg.optim.betas,
        )
    else:
        optimiser_generator = None
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    wandb_run = setup_wandb(cfg.logging, resolved_cfg) if is_rank0(rank) else None
    checkpoint_cfg = cfg.trainer.checkpoint
    ckpt_manager = CheckpointManager(checkpoint_cfg)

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

            if not cfg.freeze_generator:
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
    eval_batch_size = int(
        getattr(cfg.trainer, "eval_batch_size", cfg.trainer.batch_size)
    )
    eval_num_images = int(cfg.trainer.num_fid_eval_images)
    real_dataset_path = getattr(cfg.trainer, "real_dataset_path", None)

    if eval_only:
        eval_results: Dict[str, float] = {}
        if eval_metrics:
            should_run_eval = run_eval_all_ranks or is_rank0(rank)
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
            print("[Eval] eval_only requested but no eval_metrics configured; exiting.")
        if wandb_run is not None:
            wandb_run.finish()
        return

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
            render_conditions = trajectory.get("condition")
            policy_mod = policy.module if hasattr(policy, "module") else policy
            generator_mod = generator.module if hasattr(generator, "module") else generator
            needs_class_labels = bool(
                getattr(policy_mod, "use_class_conditioning", False)
                or getattr(generator_mod, "use_class_conditioning", False)
            )
            if render_conditions is None:
                if needs_class_labels:
                    print(
                        f"[Qualitative] Skipping rollout at update {update_idx}: class-conditioned model has no labels."
                    )
                    continue
                # For non-class-conditioned setups (e.g. Sudoku givens-only), use
                # placeholder labels so qualitative rendering still runs.
                render_labels = torch.zeros(qual_num, dtype=torch.long)
            else:
                render_labels = render_conditions[:qual_num].cpu()

            givens_batch = next_givens_batch(qual_num)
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
                givens_batch=givens_batch,
            )
            if frame_stack is not None and qual_dir is not None:
                policy_sequence_logged = False
                for sample_idx in range(min(qual_num, frame_stack.shape[1])):
                    frames = frame_stack[:, sample_idx]
                    gif_path = (
                        qual_dir / f"update_{update_idx:05d}_sample_{sample_idx:02d}.gif"
                    )
                    save_animation(frames, gif_path, qual_fps)
                    if wandb_run is not None and sample_idx == 0:
                        wandb_run.log(
                            {
                                "qualitative/animation": wandb.Video(
                                    str(gif_path),
                                    format="gif",
                                )
                            },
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
                                        wandb_payload[
                                            "qualitative/policy_rollout_steps"
                                        ] = sequence_table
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
                            if query_indices is not None and sample_idx < len(
                                query_indices
                            ):
                                query_idx_val = int(query_indices[sample_idx].item())
                            rowinfo = ""
                            if query_idx_val is not None:
                                row = query_idx_val // grid_side
                                col = query_idx_val % grid_side
                                rowinfo = f" | patch {query_idx_val} ({row}, {col})"
                            title = (
                                f"{title_prefix} | sample {sample_idx:02d}{rowinfo}"
                            )
                            heatmap_path = (
                                attn_dir / f"{source}_sample_{sample_idx:02d}.png"
                            )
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

    if wandb_run is not None:
        wandb_run.finish()
    if distributed and torch_dist.is_initialized():
        torch_dist.destroy_process_group()


if __name__ == "__main__":
    main()
