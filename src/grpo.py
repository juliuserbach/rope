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


def _ensure_finite_tensor(
    value: Optional[Tensor],
    name: str,
    *,
    step: Optional[int] = None,
) -> None:
    if not torch.is_tensor(value):
        return
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return
    bad = int((~finite).sum().item())
    total = int(value.numel())
    step_info = f" at step {step}" if step is not None else ""
    raise FloatingPointError(
        f"GRPO rollout encountered non-finite tensor '{name}'{step_info} "
        f"(bad={bad}/{total})."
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

    def _assert_cached_group_history(
        history_mask: Optional[Tensor],
        *,
        step: int,
        group_id: int,
        cache_name: str,
    ) -> None:
        prefix_rows = _prefix_history_rows(history_mask)
        if prefix_rows is not None and not bool(prefix_rows.all()):
            bad_rows = (~prefix_rows).nonzero(as_tuple=False).flatten().tolist()
            raise ValueError(
                f"Non-prefix history mask for cached {cache_name} forward at step {step} "
                f"(group_id={group_id}, bad_rows={bad_rows})."
            )
        if history_mask is None:
            return
        lengths = history_mask.to(torch.bool).sum(dim=1)
        if lengths.numel() > 1 and not bool((lengths == lengths[0]).all().item()):
            raise ValueError(
                f"Non-uniform history lengths for cached {cache_name} forward at step {step} "
                f"(group_id={group_id}, lengths={lengths.tolist()})."
            )

    def _slice_group_state(full_state: Dict[str, Any], start: int, end: int, group_id: int) -> Dict[str, Any]:
        def _slice(value: Any) -> Any:
            if not torch.is_tensor(value):
                return value
            return value[start:end]

        history_mask = full_state.get("history_mask")
        history = full_state["history"][start:end].detach().clone()
        history_latent = full_state["history_latent"][start:end].detach().clone()
        history_idx = full_state["history_idx"][start:end].detach().clone()
        history_mask_group = (
            history_mask[start:end].detach().clone()
            if torch.is_tensor(history_mask)
            else history_mask
        )
        if torch.is_tensor(history_mask_group):
            # Trim away global batch padding introduced by env.reset(max_prefill over
            # the whole batch). Each group rollout must start from its own local
            # prefix length so cache appends remain prefix-packed.
            local_lengths = history_mask_group.to(torch.bool).sum(dim=1)
            local_prefix_len = int(local_lengths.max().item()) if local_lengths.numel() else 0
            history = history[:, :local_prefix_len]
            history_latent = history_latent[:, :local_prefix_len]
            history_idx = history_idx[:, :local_prefix_len]
            history_mask_group = history_mask_group[:, :local_prefix_len]
        sliced = {
            "mask": full_state["mask"][start:end].detach().clone(),
            "gt_image": full_state["gt_image"][start:end].detach().clone(),
            "gt": full_state["gt"][start:end].detach().clone(),
            "gt_patches": full_state["gt_patches"][start:end],
            "condition": _slice(full_state.get("condition")),
            "gt_digits": _slice(full_state.get("gt_digits")),
            "given_mask": _slice(full_state.get("given_mask")),
            "given_ratio": _slice(full_state.get("given_ratio")),
            "history": history,
            "history_latent": history_latent,
            "history_idx": history_idx,
            "history_mask": history_mask_group,
            "kv_cache": env.generator.init_kv_cache(),
            "solution_set": _slice(full_state.get("solution_set")),
            "solution_mask": _slice(full_state.get("solution_mask")),
            "valid": _slice(full_state.get("valid")),
            "done_mask": _slice(full_state.get("done_mask")),
            "accumulated_log_probs": _slice(full_state.get("accumulated_log_probs")),
            "log_prob_per_patch": _slice(full_state.get("log_prob_per_patch")),
            "log_prob_noise_by_index": (
                full_state["log_prob_noise_by_index"][:, start:end]
                if torch.is_tensor(full_state.get("log_prob_noise_by_index"))
                else None
            ),
            "final_l1": (
                _slice(full_state.get("final_l1"))
                if torch.is_tensor(full_state.get("final_l1"))
                else full_state.get("final_l1")
            ),
            "rollout_group_id": group_id,
        }
        for key, value in full_state.items():
            if key in sliced:
                continue
            if torch.is_tensor(value):
                if value.ndim >= 1 and value.shape[0] == full_state["mask"].shape[0]:
                    sliced[key] = value[start:end]
                    continue
                if value.ndim >= 2 and value.shape[1] == full_state["mask"].shape[0]:
                    sliced[key] = value[:, start:end]
                    continue
            sliced[key] = value
        return sliced

    def _collect_group(group_state: Dict[str, Any], *, group_id: int) -> Dict[str, Any]:
        policy_cache = None
        init_cache = getattr(policy, "init_kv_cache", None)
        if callable(init_cache):
            policy_cache = init_cache()
        policy_context_factory = policy_amp_context or nullcontext
        generator_context_factory = generator_amp_context or nullcontext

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
        timing_stats: Dict[str, float] | None = {"rollout/steps": 0.0} if collect_timing else None
        steps_taken = 0
        state_local = group_state

        given_mask_local = state_local.get("given_mask")
        if torch.is_tensor(given_mask_local) and given_mask_local.ndim == 2:
            start_t_per_sample_local = given_mask_local.to(torch.long).sum(dim=1)
        elif torch.is_tensor(state_local.get("given_ratio")):
            start_t_per_sample_local = (
                state_local["given_ratio"].to(device=device, dtype=torch.float32)
                * float(env.seq_len)
            ).to(torch.long)
        else:
            start_t_per_sample_local = torch.zeros(
                state_local["mask"].shape[0], device=device, dtype=torch.long
            )
        start_t_local = (
            int(start_t_per_sample_local.min().item())
            if start_t_per_sample_local.numel() > 0
            else 0
        )

        for t in range(env.seq_len):
            history = state_local["history"]
            history_idx = state_local["history_idx"]
            mask = state_local["mask"]
            condition = state_local.get("condition")
            history_mask = state_local.get("history_mask")
            done_mask = state_local.get("done_mask")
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
            if policy_cache is not None:
                _assert_cached_group_history(
                    history_mask,
                    step=t,
                    group_id=group_id,
                    cache_name="policy",
                )
            if state_local.get("kv_cache") is not None:
                _assert_cached_group_history(
                    history_mask,
                    step=t,
                    group_id=group_id,
                    cache_name="generator",
                )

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

            with policy_context_factory():
                policy_out = _timed_call(
                    lambda: policy(
                        history,
                        history_idx,
                        policy_mask,
                        condition,
                        history_mask=history_mask,
                        cache=policy_cache,
                    ),
                    device=device,
                    stats=timing_stats,
                    key="rollout/policy_forward",
                )

            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
            if hasattr(dist, "logits"):
                _ensure_finite_tensor(getattr(dist, "logits"), "policy_logits", step=t)
            action = _timed_call(
                lambda: dist.sample(),
                device=device,
                stats=timing_stats,
                key="rollout/policy_sample",
            )
            log_prob = _timed_call(
                lambda: dist.log_prob(action),
                device=device,
                stats=timing_stats,
                key="rollout/policy_log_prob",
            )
            _ensure_finite_tensor(log_prob, "policy_log_prob", step=t)

            with generator_context_factory():
                next_state, reward, _, _ = _timed_call(
                    lambda: env.step(
                        state_local,
                        action,
                        t,
                        fast_rollout=fast_rollout,
                        timing=timing_stats,
                    ),
                    device=device,
                    stats=timing_stats,
                    key="rollout/env_step_total",
                )
            _ensure_finite_tensor(reward, "env_reward", step=t)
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

            state_local = next_state
            steps_taken += 1

        traj_local: Dict[str, Any] = {
            "state_final": state_local,
            "start_t": start_t_local,
            "start_t_per_sample": start_t_per_sample_local.detach().clone(),
            "given_ratio": state_local["given_ratio"].detach().clone(),
            "history_full": state_local["history"].detach().clone(),
            "history_idx_full": state_local["history_idx"].detach().clone(),
            "history_mask_full": (
                state_local["history_mask"].detach().clone()
                if state_local.get("history_mask") is not None
                else None
            ),
            "mask_full": state_local["mask"].detach().clone(),
            "condition": (
                state_local["condition"].detach().clone()
                if state_local.get("condition") is not None
                else None
            ),
        }
        if not minimal_trajectory:
            traj_local["final_valid"] = state_local["valid"].detach().clone()
            final_l1 = state_local.get("final_l1")
            if final_l1 is not None:
                traj_local["final_l1"] = final_l1.detach().clone()
            accum = state_local.get("accumulated_log_probs")
            if accum is not None:
                traj_local["accumulated_log_probs"] = accum.detach().clone()
            if timing_stats is not None:
                traj_local["timing"] = timing_stats

            b_group = state_local["mask"].shape[0]
            if actions:
                traj_local["actions"] = torch.stack(actions)
                traj_local["log_probs"] = torch.stack(log_probs)
                traj_local["rewards"] = torch.stack(rewards)
                traj_local["active"] = torch.stack(active_masks)
                traj_local["valids"] = torch.stack(valids)
            else:
                traj_local["actions"] = torch.empty((0, b_group), device=device, dtype=torch.long)
                traj_local["log_probs"] = torch.empty((0, b_group), device=device, dtype=torch.float32)
                traj_local["rewards"] = torch.empty((0, b_group), device=device, dtype=torch.float32)
                traj_local["active"] = torch.empty((0, b_group), device=device, dtype=torch.bool)
                traj_local["valids"] = torch.empty((0, b_group), device=device, dtype=torch.bool)
            traj_local["masks"] = masks
            if store_step_states:
                traj_local["histories"] = histories
                traj_local["history_idx"] = history_indices
                traj_local["history_masks"] = history_masks
                if conditions:
                    traj_local["conditions"] = torch.stack(conditions)
            if log_prob_sample_vars:
                traj_local["log_prob_sample_var"] = torch.stack(log_prob_sample_vars)
            if log_prob_mean_vars:
                traj_local["log_prob_mean_var"] = torch.stack(log_prob_mean_vars)
        return traj_local

    def _pad_history_axis(tensor: Tensor, target_len: int, pad_value: float | bool | int) -> Tensor:
        if tensor.shape[1] >= target_len:
            return tensor
        pad_shape = (tensor.shape[0], target_len - tensor.shape[1], *tensor.shape[2:])
        pad = torch.full(pad_shape, pad_value, device=tensor.device, dtype=tensor.dtype)
        return torch.cat([tensor, pad], dim=1)

    full_state = env.reset(given_ratio=given_ratio, group_size=group_size)
    if minimal_trajectory:
        init_state = {
            "gt_patches": full_state["gt_patches"],
        }
    else:
        init_state = {
            "history": full_state["history"].detach().clone(),
            "history_latent": full_state["history_latent"].detach().clone(),
            "history_idx": full_state["history_idx"].detach().clone(),
            "history_mask": (
                full_state["history_mask"].detach().clone()
                if full_state.get("history_mask") is not None
                else None
            ),
            "mask": full_state["mask"].detach().clone(),
            "condition": (
                full_state["condition"].detach().clone()
                if full_state.get("condition") is not None
                else None
            ),
            "gt_patches": full_state["gt_patches"],
            "gt_image": full_state["gt_image"].detach().clone(),
            "gt": (
                full_state["gt"].detach().clone()
                if full_state.get("gt") is not None and torch.is_tensor(full_state.get("gt"))
                else full_state["gt_image"].detach().clone()
            ),
            "gt_digits": full_state.get("gt_digits"),
            "given_mask": full_state.get("given_mask"),
            "given_ratio": full_state.get("given_ratio"),
            "valid": full_state.get("valid"),
            "done_mask": full_state.get("done_mask"),
            "log_prob_per_patch": (
                full_state["log_prob_per_patch"].detach().clone()
                if full_state.get("log_prob_per_patch") is not None
                else None
            ),
            "log_prob_noise_by_index": full_state.get("log_prob_noise_by_index"),
        }

    batch_size = int(full_state["mask"].shape[0])
    if group_size <= 0:
        group_size = batch_size
    group_trajs: List[Dict[str, Any]] = []
    for group_id, start in enumerate(range(0, batch_size, group_size)):
        end = min(start + group_size, batch_size)
        group_state = _slice_group_state(full_state, start, end, group_id)
        group_trajs.append(_collect_group(group_state, group_id=group_id))

    trajectory: Dict[str, Any] = {"init_state": init_state}
    trajectory["given_ratio"] = torch.cat([g["given_ratio"] for g in group_trajs], dim=0)
    trajectory["start_t_per_sample"] = torch.cat(
        [g["start_t_per_sample"] for g in group_trajs], dim=0
    )
    trajectory["start_t"] = int(trajectory["start_t_per_sample"].min().item())
    max_final_len = max(int(g["history_full"].shape[1]) for g in group_trajs)
    trajectory["history_full"] = torch.cat(
        [_pad_history_axis(g["history_full"], max_final_len, 0.0) for g in group_trajs],
        dim=0,
    )
    trajectory["history_idx_full"] = torch.cat(
        [_pad_history_axis(g["history_idx_full"], max_final_len, -1) for g in group_trajs],
        dim=0,
    )
    if all(g.get("history_mask_full") is not None for g in group_trajs):
        trajectory["history_mask_full"] = torch.cat(
            [_pad_history_axis(g["history_mask_full"], max_final_len, False) for g in group_trajs],
            dim=0,
        )
    condition_full = [g.get("condition") for g in group_trajs]
    if condition_full and all(torch.is_tensor(c) for c in condition_full):
        trajectory["condition"] = torch.cat(condition_full, dim=0)

    if not minimal_trajectory:
        t_max = max(int(g["rewards"].shape[0]) for g in group_trajs)
        timing_stats: Dict[str, float] | None = {"rollout/steps": 0.0} if collect_timing else None
        if timing_stats is not None:
            for g in group_trajs:
                if isinstance(g.get("timing"), dict):
                    for key, value in g["timing"].items():
                        _add_timing(timing_stats, key, value)

        if t_max == 0:
            trajectory["masks"] = []
            trajectory["active"] = torch.empty((0, batch_size), device=device, dtype=torch.bool)
            trajectory["actions"] = torch.empty((0, batch_size), device=device, dtype=torch.long)
            trajectory["log_probs"] = torch.empty((0, batch_size), device=device, dtype=torch.float32)
            trajectory["rewards"] = torch.empty((0, batch_size), device=device, dtype=torch.float32)
            trajectory["valids"] = torch.empty((0, batch_size), device=device, dtype=torch.bool)
            trajectory["final_valid"] = torch.cat([g["final_valid"] for g in group_trajs], dim=0)
            if timing_stats is not None:
                trajectory["timing"] = timing_stats
        else:
            active_steps: List[Tensor] = []
            action_steps: List[Tensor] = []
            log_prob_steps: List[Tensor] = []
            reward_steps: List[Tensor] = []
            valid_steps: List[Tensor] = []
            mask_steps: List[Tensor] = []
            history_steps: List[Tensor] = []
            history_idx_steps: List[Tensor] = []
            history_mask_steps: List[Tensor] = []
            condition_steps: List[Tensor] = []
            sample_var_steps: List[Tensor] = []
            mean_var_steps: List[Tensor] = []

            for t in range(t_max):
                step_active: List[Tensor] = []
                step_actions: List[Tensor] = []
                step_log_probs: List[Tensor] = []
                step_rewards: List[Tensor] = []
                step_valids: List[Tensor] = []
                step_masks: List[Tensor] = []
                step_histories: List[Tensor] = []
                step_history_idx: List[Tensor] = []
                step_history_mask: List[Tensor] = []
                step_conditions: List[Tensor] = []
                step_sample_var: List[Tensor] = []
                step_mean_var: List[Tensor] = []

                for g in group_trajs:
                    b_group = g["history_full"].shape[0]
                    if t < g["rewards"].shape[0]:
                        step_active.append(g["active"][t])
                        step_actions.append(g["actions"][t])
                        step_log_probs.append(g["log_probs"][t])
                        step_rewards.append(g["rewards"][t])
                        step_valids.append(g["valids"][t])
                        step_masks.append(g["masks"][t])
                        if store_step_states:
                            step_histories.append(g["histories"][t])
                            step_history_idx.append(g["history_idx"][t])
                            if g.get("history_masks"):
                                step_history_mask.append(g["history_masks"][t])
                            if "conditions" in g:
                                step_conditions.append(g["conditions"][t])
                        if "log_prob_sample_var" in g:
                            step_sample_var.append(g["log_prob_sample_var"][t])
                        if "log_prob_mean_var" in g:
                            step_mean_var.append(g["log_prob_mean_var"][t])
                    else:
                        step_active.append(torch.zeros(b_group, device=device, dtype=torch.bool))
                        step_actions.append(torch.zeros_like(g["actions"][0]))
                        step_log_probs.append(torch.zeros(b_group, device=device, dtype=torch.float32))
                        step_rewards.append(torch.zeros(b_group, device=device, dtype=torch.float32))
                        step_valids.append(g["final_valid"].to(device=device, dtype=torch.bool))
                        pad_mask = torch.zeros_like(g["mask_full"], dtype=torch.bool)
                        pad_mask[:, 0] = True
                        step_masks.append(pad_mask)
                        if store_step_states:
                            step_histories.append(g["history_full"])
                            step_history_idx.append(g["history_idx_full"])
                            if g.get("history_mask_full") is not None:
                                step_history_mask.append(g["history_mask_full"])
                            if g.get("condition") is not None:
                                step_conditions.append(g["condition"])
                        if "log_prob_sample_var" in g:
                            step_sample_var.append(
                                torch.zeros(
                                    b_group,
                                    device=device,
                                    dtype=g["log_prob_sample_var"].dtype,
                                )
                            )
                        if "log_prob_mean_var" in g:
                            step_mean_var.append(
                                torch.zeros(
                                    b_group,
                                    device=device,
                                    dtype=g["log_prob_mean_var"].dtype,
                                )
                            )

                active_steps.append(torch.cat(step_active, dim=0))
                action_steps.append(torch.cat(step_actions, dim=0))
                log_prob_steps.append(torch.cat(step_log_probs, dim=0))
                reward_steps.append(torch.cat(step_rewards, dim=0))
                valid_steps.append(torch.cat(step_valids, dim=0))
                mask_steps.append(torch.cat(step_masks, dim=0))

                if store_step_states and step_histories:
                    max_hist_len = max(int(x.shape[1]) for x in step_histories)
                    history_steps.append(
                        torch.cat(
                            [_pad_history_axis(x, max_hist_len, 0.0) for x in step_histories],
                            dim=0,
                        )
                    )
                    history_idx_steps.append(
                        torch.cat(
                            [_pad_history_axis(x, max_hist_len, -1) for x in step_history_idx],
                            dim=0,
                        )
                    )
                    if len(step_history_mask) == len(step_histories):
                        history_mask_steps.append(
                            torch.cat(
                                [_pad_history_axis(x, max_hist_len, False) for x in step_history_mask],
                                dim=0,
                            )
                        )
                    if len(step_conditions) == len(step_histories):
                        condition_steps.append(torch.cat(step_conditions, dim=0))
                if step_sample_var:
                    sample_var_steps.append(torch.cat(step_sample_var, dim=0))
                if step_mean_var:
                    mean_var_steps.append(torch.cat(step_mean_var, dim=0))

            trajectory["masks"] = mask_steps
            trajectory["active"] = torch.stack(active_steps)
            trajectory["actions"] = torch.stack(action_steps)
            trajectory["log_probs"] = torch.stack(log_prob_steps)
            trajectory["rewards"] = torch.stack(reward_steps)
            trajectory["valids"] = torch.stack(valid_steps)
            trajectory["final_valid"] = torch.cat([g["final_valid"] for g in group_trajs], dim=0)
            if store_step_states:
                trajectory["histories"] = history_steps
                trajectory["history_idx"] = history_idx_steps
                if history_mask_steps:
                    trajectory["history_masks"] = history_mask_steps
                if condition_steps:
                    trajectory["conditions"] = torch.stack(condition_steps)
            if sample_var_steps:
                trajectory["log_prob_sample_var"] = torch.stack(sample_var_steps)
            if mean_var_steps:
                trajectory["log_prob_mean_var"] = torch.stack(mean_var_steps)
            if timing_stats is not None:
                trajectory["timing"] = timing_stats

        if any("final_l1" in g for g in group_trajs):
            final_l1_list = []
            for g in group_trajs:
                if "final_l1" in g:
                    final_l1_list.append(g["final_l1"])
                else:
                    final_l1_list.append(
                        torch.zeros(g["history_full"].shape[0], device=device, dtype=torch.float32)
                    )
            trajectory["final_l1"] = torch.cat(final_l1_list, dim=0)
        if any("accumulated_log_probs" in g for g in group_trajs):
            accum_list = []
            for g in group_trajs:
                if "accumulated_log_probs" in g:
                    accum_list.append(g["accumulated_log_probs"])
                else:
                    accum_list.append(
                        torch.zeros(g["history_full"].shape[0], device=device, dtype=torch.float32)
                    )
            trajectory["accumulated_log_probs"] = torch.cat(accum_list, dim=0)

    diffusion_reward_mode = env.diffusion_reward_mode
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
                    int(trajectory["start_t"]),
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
            batch_chunk = int(env.diffusion_reward_batch_chunk)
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

    ent_coef = float(grpo_cfg.entropy_coef)
    max_grad_norm = float(grpo_cfg.max_grad_norm)
    num_grpo_steps = max(1, int(grpo_cfg.grpo_epochs))
    policy_loss_weighting = str(
        getattr(grpo_cfg, "policy_loss_weighting", "per_step")
    ).strip().lower()
    if policy_loss_weighting not in {"per_step", "per_trajectory"}:
        raise ValueError(
            "grpo.policy_loss_weighting must be 'per_step' or 'per_trajectory'."
        )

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
    seq_start_per_sample: Optional[Tensor] = None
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
        start_t_per_sample = trajectory.get("start_t_per_sample")
        if torch.is_tensor(start_t_per_sample):
            if start_t_per_sample.shape[0] != batch_size:
                raise ValueError(
                    "Trajectory start_t_per_sample batch size does not match actions."
                )
            seq_start_per_sample = start_t_per_sample.to(
                device=device, dtype=torch.long
            )
        else:
            start_t = int(trajectory.get("start_t", 0))
            seq_start_per_sample = torch.full(
                (batch_size,),
                start_t,
                device=device,
                dtype=torch.long,
            )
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
            if seq_start_per_sample is None:
                if logits_seq.shape[1] < T:
                    raise ValueError(
                        "Sequence logits shorter than action sequence; check history length."
                    )
                if logits_seq.shape[1] > T:
                    logits_seq = logits_seq[:, -T:]
                if logits_seq.ndim == 3:
                    return logits_seq.transpose(0, 1)  # (T, B, N)
                return logits_seq.permute(1, 0, 2, 3)  # (T, B, K, N)

            # Align per-step logits using each sample's rollout start offset.
            seq_len = logits_seq.shape[1]
            if seq_len <= 0:
                raise ValueError("sequence_logits returned an empty sequence.")
            step_offsets = torch.arange(
                T, device=device, dtype=torch.long
            ).unsqueeze(0)
            gather_idx = seq_start_per_sample.unsqueeze(1) + step_offsets
            valid_idx = (gather_idx >= 0) & (gather_idx < seq_len)
            gather_idx = gather_idx.clamp(min=0, max=seq_len - 1)
            if logits_seq.ndim == 3:
                gather_index = gather_idx.unsqueeze(-1).expand(
                    -1, -1, logits_seq.shape[-1]
                )
                aligned = torch.gather(logits_seq, 1, gather_index)
                if not bool(valid_idx.all()):
                    aligned = torch.where(
                        valid_idx.unsqueeze(-1),
                        aligned,
                        torch.zeros_like(aligned),
                    )
                return aligned.transpose(0, 1)  # (T, B, N)
            gather_index = gather_idx.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, logits_seq.shape[2], logits_seq.shape[3]
            )
            aligned = torch.gather(logits_seq, 1, gather_index)
            if not bool(valid_idx.all()):
                aligned = torch.where(
                    valid_idx.unsqueeze(-1).unsqueeze(-1),
                    aligned,
                    torch.zeros_like(aligned),
                )
            return aligned.permute(1, 0, 2, 3)  # (T, B, K, N)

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

    adv_matrix = advantages.detach().to(device=device)
    if adv_matrix.shape != active_mask.shape:
        raise ValueError(
            "advantages shape must match active mask shape (T, B) in GRPO update."
        )
    adv_flat = adv_matrix.reshape(-1)
    active_mask_flat = active_mask.reshape(-1)
    if not active_mask_flat.any():
        return stats
    adv = adv_flat[active_mask_flat]

    policy_loss_sum = 0.0
    entropy_sum = 0.0
    entropy_raw_sum = 0.0
    grad_norm_sum = 0.0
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
        _ensure_finite_tensor(logits, "policy_update_logits", step=step_idx)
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
            actions_flat = actions.reshape(-1)
            logprob_all = log_probs_flat.gather(-1, actions_flat.unsqueeze(-1)).squeeze(-1)
            entropy_all = -(log_probs_flat.exp() * log_probs_flat).sum(dim=-1)
            entropy_all = entropy_all.view(logits.shape[0], logits.shape[1])
            n_valid = candidate_masks.sum(dim=-1).to(dtype=entropy_all.dtype)
            norm = n_valid.log().clamp_min(1e-8)
            entropy_norm = entropy_all / norm
            entropy_mask = active_mask & (n_valid > 1)
            logprob_all = logprob_all.view(logits.shape[0], logits.shape[1])
            logprob = logprob_all.reshape(-1)[active_mask_flat]
        _ensure_finite_tensor(logprob, "policy_update_logprob", step=step_idx)

        if policy_loss_weighting == "per_trajectory":
            active_float = active_mask.to(dtype=logprob_all.dtype)
            counts = active_float.sum(dim=0).clamp_min(1.0)
            weighted = -(logprob_all * adv_matrix) * active_float
            per_trajectory_loss = weighted.sum(dim=0) / counts
            valid_trajectories = active_mask.any(dim=0)
            policy_loss = per_trajectory_loss[valid_trajectories].mean()
        else:
            policy_loss = -(logprob * adv).mean()
        if entropy_mask.any():
            entropy = entropy_norm[entropy_mask].mean()
            entropy_raw = entropy_all[entropy_mask].mean()
        else:
            entropy = torch.zeros((), device=entropy_all.device, dtype=entropy_all.dtype)
            entropy_raw = torch.zeros(
                (), device=entropy_all.device, dtype=entropy_all.dtype
            )

        loss = policy_loss - ent_coef * entropy_raw
        _ensure_finite_tensor(loss, "policy_update_loss", step=step_idx)

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimiser.step()

        policy_loss_sum += policy_loss.item()
        entropy_sum += entropy.item()
        entropy_raw_sum += entropy_raw.item()
        grad_norm_sum += float(grad_norm)
        updates_done += 1

    if updates_done > 0:
        stats["policy_loss"] = policy_loss_sum / updates_done
        stats["entropy"] = entropy_sum / updates_done
        stats["entropy_raw"] = entropy_raw_sum / updates_done
        # PPO clipping is disabled in this update path; keep these keys for logger compatibility.
        stats["approx_kl"] = 0.0
        stats["clipfrac"] = 0.0
        stats["grad_norm"] = grad_norm_sum / updates_done
        stats["updates"] = updates_done
    return stats
