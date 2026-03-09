"""GRPO rollout collection, diagnostics, and policy update utilities."""

from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any, Callable, Dict, List, Optional

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from src.env import Environment
from src.policy import PointerPlanner
from src.evaluation.policy_eval import _compare_cache_vs_sequence_logprobs


def _add_timing(stats: Optional[Dict[str, float]], key: str, value: float) -> None:
    if stats is None:
        return
    stats[key] = float(stats.get(key, 0.0) + float(value))


def _timed_call(
    fn: Callable[[], Any],
    *,
    device: torch.device,
    stats: Optional[Dict[str, float]],
    key: str,
) -> Any:
    if stats is None:
        return fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
    start = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
    _add_timing(stats, key, time.perf_counter() - start)
    return out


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


def _uniform_history_lengths(history_mask: Optional[Tensor]) -> bool:
    """Return True when all batch rows have the same valid-history length."""
    if history_mask is None:
        return True
    mask_bool = history_mask.to(torch.bool)
    if mask_bool.ndim != 2 or mask_bool.shape[0] <= 1:
        return True
    lengths = mask_bool.sum(dim=1)
    return bool((lengths == lengths[0]).all().item())


def _rewind_policy_cache_one(cache: Any) -> bool:
    cached_len = int(getattr(cache, "cached_len", 0))
    if cached_len <= 0:
        return True
    new_len = cached_len - 1
    layer_states = getattr(cache, "layer_states", None)
    if not isinstance(layer_states, list):
        return False
    for state in layer_states:
        if state is None:
            continue
        key = getattr(state, "key", None)
        value = getattr(state, "value", None)
        if key is None or value is None:
            return False
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            return False
        if key.ndim < 4 or value.ndim < 4:
            return False
        if key.shape[2] < cached_len or value.shape[2] < cached_len:
            return False
        state.key = key[:, :, :new_len, :]
        state.value = value[:, :, :new_len, :]
    key_padding_mask = getattr(cache, "key_padding_mask", None)
    if torch.is_tensor(key_padding_mask):
        if key_padding_mask.shape[-1] < cached_len:
            return False
        cache.key_padding_mask = key_padding_mask[..., :new_len]
    if hasattr(cache, "last_hidden"):
        cache.last_hidden = None
    cache.cached_len = new_len
    return True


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
                policy_actions = actions_step[b].reshape(-1).tolist()
                for policy_action in policy_actions:
                    action_int = int(policy_action)
                    if action_int >= 0 and mask_b[action_int]:
                        selected_actions.append(action_int)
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
    collect_timing: bool = False,
    minimal_trajectory: bool = False,
) -> Dict[str, Any]:

    # Reset environment
    state = env.reset(given_ratio=given_ratio, group_size=group_size)
    if minimal_trajectory:
        init_state = {
            "gt_patches": state["gt_patches"],
        }
    else:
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
            "log_prob_per_patch": (
                state["log_prob_per_patch"].detach().clone()
                if state.get("log_prob_per_patch") is not None
                else None
            ),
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
    valids: List[Tensor] = []
    log_prob_sample_vars: List[Tensor] = []
    log_prob_mean_vars: List[Tensor] = []
    policy_cache_reset_flags: List[bool] = []
    policy_cache_rewind_flags: List[bool] = []
    timing_stats: Dict[str, float] | None = {"rollout/steps": 0.0} if collect_timing else None
    steps_taken = 0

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
        cache_reset_needed = bool(state.get("policy_cache_needs_reset", False))
        cache_rewind_needed = bool(state.get("policy_cache_rewind_one", False))
        if (not disable_policy_cache) and policy_cache is not None:
            if cache_reset_needed:
                policy_cache = init_cache()
            elif cache_rewind_needed:
                rewound = _rewind_policy_cache_one(policy_cache)
                if not rewound:
                    policy_cache = init_cache()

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
        if bool(done_mask.all()) and steps_taken > 0:
            break
        active_mask = ~done_mask
        if timing_stats is not None:
            _add_timing(timing_stats, "rollout/steps", 1.0)
            _add_timing(
                timing_stats,
                "rollout/active_rows",
                float(active_mask.to(torch.float32).sum().item()),
            )
        policy_mask = _ensure_policy_candidate_mask(mask, done_mask)
        if (not disable_policy_cache) and policy_cache is not None:
            prefix_rows = _prefix_history_rows(history_mask)
            uniform_lengths = _uniform_history_lengths(history_mask)
            if (prefix_rows is not None and not bool(prefix_rows.all())) or (not uniform_lengths):
                # Mixed per-sample givens can make cache updates drift from full-sequence
                # computation. Fall back to non-cached policy forward.
                disable_policy_cache = True
                policy_cache = None

        # cache pre-action state for GRPO update (detach/clone to avoid later mutation)
        if not minimal_trajectory:
            if store_step_states:
                histories.append(history.detach().clone())
                history_indices.append(history_idx.detach().clone())
            masks.append(mask.detach().clone())
            active_masks.append(active_mask.detach().clone())
            if store_step_states and history_mask is not None:
                history_masks.append(history_mask.detach().clone())
            if store_step_states and condition is not None:
                conditions.append(condition.detach().clone())
            policy_cache_reset_flags.append(cache_reset_needed)
            policy_cache_rewind_flags.append(cache_rewind_needed)

        with policy_context_factory():
            policy_out = _timed_call(
                lambda: policy(
                    history,
                    history_idx,
                    policy_mask,
                    condition,
                    cache=policy_cache,
                ),
                device=device,
                stats=timing_stats,
                key="rollout/policy_forward",
            )

        if isinstance(policy_out, tuple):
            dist = policy_out[0]
        else:
            dist = policy_out
        action = _timed_call(
            lambda: dist.sample(),
            device=device,
            stats=timing_stats,
            key="rollout/policy_sample",
        )  # (B,)
        log_prob = _timed_call(
            lambda: dist.log_prob(action),
            device=device,
            stats=timing_stats,
            key="rollout/policy_log_prob",
        )  # (B,)

        with generator_context_factory():
            next_state, reward, done, _ = _timed_call(
                lambda: env.step(
                    state,
                    action,
                    t,
                    fast_rollout=fast_rollout,
                    timing=timing_stats,
                ),
                device=device,
                stats=timing_stats,
                key="rollout/env_step_total",
            )
        step_log_prob_sample_var = next_state.get("log_prob_sample_var")
        if (not minimal_trajectory) and step_log_prob_sample_var is not None:
            log_prob_sample_vars.append(step_log_prob_sample_var.detach())
            step_log_prob_mean_var = next_state.get("log_prob_mean_var")
            if step_log_prob_mean_var is not None:
                log_prob_mean_vars.append(step_log_prob_mean_var.detach())

        if not minimal_trajectory:
            actions.append(action.detach())
            log_probs.append(log_prob.detach())
            rewards.append(reward.detach())
            valids.append(next_state["valid"].detach())

        state = next_state
        steps_taken += 1

    trajectory: Dict[str, Any] = {"init_state": init_state}
    if not minimal_trajectory:
        trajectory.update(
            {
                "masks": masks,
                "active": torch.stack(active_masks),  # (T, B) active before each action
                "actions": torch.stack(actions),  # (T, B)
                "log_probs": torch.stack(log_probs),  # (T, B)
                "rewards": torch.stack(rewards),  # (T, B)
                "valids": torch.stack(valids),  # (T, B) validity after each action
            }
        )
        if store_step_states:
            trajectory["histories"] = histories
            trajectory["history_idx"] = history_indices
            trajectory["history_masks"] = history_masks
            trajectory["policy_cache_reset"] = policy_cache_reset_flags
            trajectory["policy_cache_rewind"] = policy_cache_rewind_flags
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
    if not minimal_trajectory:
        final_valid = state.get("valid")
        if final_valid is not None:
            trajectory["final_valid"] = final_valid.detach().clone()
        final_l1 = state.get("final_l1")
        if final_l1 is not None:
            trajectory["final_l1"] = final_l1.detach().clone()
        accumulated_log_probs = state.get("accumulated_log_probs")
        if accumulated_log_probs is not None:
            trajectory["accumulated_log_probs"] = accumulated_log_probs.detach().clone()
        if timing_stats is not None:
            trajectory["timing"] = timing_stats
    trajectory["start_t"] = start_t
    trajectory["start_t_per_sample"] = start_t_per_sample.detach().clone()
    diffusion_reward_mode = getattr(env, "diffusion_reward_mode", "per_step")
    if (
        (not minimal_trajectory)
        and diffusion_reward_mode == "post_episode"
        and env.diffusion_reward
    ):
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
    actions: Tensor = trajectory["actions"]  # (T, B) or (T, B, K)
    old_log_probs: Tensor = trajectory["log_probs"]  # (T, B)
    masks: List[Tensor] = trajectory["masks"]

    if actions.ndim == 2:
        T, batch_size = actions.shape
        multi_action = False
        action_k = 1
    elif actions.ndim == 3:
        T, batch_size, action_k = actions.shape
        multi_action = True
    else:
        raise ValueError("trajectory['actions'] must have shape (T,B) or (T,B,K).")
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
        active_mask = torch.ones((T, batch_size), dtype=torch.bool, device=device)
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
                raise RuntimeError(
                    "Policy forward must support `return_sequence_logits` for GRPO updates. "
                    "Unwrapped `sequence_logits` fallback was removed to keep DDP gradient sync safe."
                ) from exc
            if logits_seq.ndim not in {3, 4}:
                raise ValueError("sequence_logits must return (B, T, N) or (B, T, K, N) logits.")
            if logits_seq.shape[1] < T:
                raise ValueError(
                    "Sequence logits shorter than action sequence; check history length."
                )
            if logits_seq.shape[1] > T:
                logits_seq = logits_seq[:, -T:]
            if logits_seq.ndim == 3:
                return logits_seq.transpose(0, 1)  # (T, B, N)
            return logits_seq.permute(1, 0, 2, 3)  # (T, B, K, N)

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
        return torch.stack(logits_steps, dim=0)  # (T, B, N) or (T, B, K, N)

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

    def _joint_logprob_entropy_k(
        logits_k: Tensor, actions_k: Tensor, base_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Compute per-step joint log-prob and entropy terms for K no-replacement heads.
        logits_k: (T, B, K, N), actions_k: (T, B, K), base_mask: (T, B, N)
        """
        if logits_k.ndim != 4:
            raise ValueError("Expected logits_k shape (T, B, K, N).")
        if actions_k.ndim != 3:
            raise ValueError("Expected actions_k shape (T, B, K).")
        if base_mask.ndim != 3:
            raise ValueError("Expected base_mask shape (T, B, N).")
        if logits_k.shape[:3] != actions_k.shape:
            raise ValueError("logits_k/action_k shape mismatch.")
        if logits_k.shape[0] != base_mask.shape[0] or logits_k.shape[1] != base_mask.shape[1]:
            raise ValueError("logits_k/base_mask shape mismatch.")
        if logits_k.shape[3] != base_mask.shape[2]:
            raise ValueError("Action dimension mismatch between logits and candidate mask.")

        mask_fill = torch.finfo(logits_k.dtype).min
        avail = base_mask.clone()
        joint_logprob = torch.zeros(logits_k.shape[:2], device=logits_k.device, dtype=logits_k.dtype)
        entropy_raw = torch.zeros_like(joint_logprob)
        entropy_norm = torch.zeros_like(joint_logprob)
        entropy_mask = torch.zeros_like(joint_logprob, dtype=torch.bool)

        for head in range(logits_k.shape[2]):
            logits_h = logits_k[:, :, head, :].masked_fill(~avail, mask_fill)
            log_probs_h = torch.log_softmax(logits_h, dim=-1)
            probs_h = log_probs_h.exp()
            actions_h = actions_k[:, :, head]
            has_avail = avail.any(dim=-1)
            valid_h = has_avail & (actions_h >= 0)
            safe_actions_h = actions_h.clamp(min=0, max=logits_k.shape[-1] - 1)

            picked_h = log_probs_h.gather(-1, safe_actions_h.unsqueeze(-1)).squeeze(-1)
            joint_logprob = joint_logprob + torch.where(
                valid_h, picked_h, torch.zeros_like(picked_h)
            )

            entropy_h = -(probs_h * log_probs_h).sum(dim=-1)
            n_valid_h = avail.sum(dim=-1).to(dtype=entropy_h.dtype)
            entropy_h_norm = entropy_h / n_valid_h.log().clamp_min(1e-8)
            entropy_raw = entropy_raw + torch.where(
                valid_h, entropy_h, torch.zeros_like(entropy_h)
            )
            entropy_norm = entropy_norm + torch.where(
                valid_h, entropy_h_norm, torch.zeros_like(entropy_h_norm)
            )
            entropy_mask = entropy_mask | (valid_h & (n_valid_h > 1))

            chosen_mask = torch.zeros_like(avail)
            chosen_mask.scatter_(2, safe_actions_h.unsqueeze(-1), True)
            chosen_mask = chosen_mask & valid_h.unsqueeze(-1)
            avail = avail & (~chosen_mask)

        return joint_logprob, entropy_raw, entropy_norm, entropy_mask

    for step_idx in range(num_grpo_steps):
        with context_factory():
            logits = compute_logits()
        logits = logits.float()
        if logits.shape[0] != candidate_masks.shape[0]:
            raise ValueError("Candidate masks do not align with sequence logits.")

        if multi_action:
            if logits.ndim != 4:
                raise ValueError("For multi-action updates, expected logits with shape (T, B, K, N).")
            if logits.shape[2] != action_k:
                raise ValueError("Policy logits K dimension does not match action tensor K.")
            logprob_all, entropy_all, entropy_norm, entropy_mask = _joint_logprob_entropy_k(
                logits_k=logits,
                actions_k=actions.long(),
                base_mask=candidate_masks,
            )
            logprob = logprob_all.reshape(-1)[active_mask_flat]
        else:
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
            actions_flat = actions.reshape(-1)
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

        optimiser.zero_grad(set_to_none=True)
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
