"""Policy evaluation and diagnostics helpers."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.combined_generator import CombinedGenerator
from src.env import Environment
from src.policy import PointerPlanner
from src.vae import AutoencoderKL
from src import fid_eval, mnist_sudoku_evaluation
from src.policy_visualization import build_prefill_state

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
        distributed_eval = (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        )
        show_progress = not (distributed_eval and dist.get_rank() != 0)
        was_policy_train = policy.training
        was_generator_train = generator.training
        policy.eval()
        generator.eval()
        try:
            for given_numbers in given_sudoku_numbers:
                evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
                    classifier_path=str(accuracy_ckpt),
                    device=device,
                )
                combo = CombinedGenerator(planner=policy, generator=generator)

                processed = 0
                valid_scores: list[torch.Tensor] = []
                l1_scores: list[torch.Tensor] = []
                eval_loader_batch_size = int(
                    getattr(eval_loader, "batch_size", sample_batch_size)
                    or sample_batch_size
                )
                max_batches = max(
                    1, math.ceil(num_eval_images / max(eval_loader_batch_size, 1))
                )
                loader_len = len(eval_loader) if hasattr(eval_loader, "__len__") else None
                total_batches = (
                    min(max_batches, loader_len)
                    if loader_len is not None
                    else max_batches
                )
                with tqdm(
                    total=total_batches,
                    desc=f"Policy eval accuracy ({given_numbers} givens)",
                    disable=not show_progress,
                ) as progress_bar:
                    with torch.no_grad():
                        for batch in eval_loader:
                            if processed >= num_eval_images:
                                break
                            images, labels = batch
                            images = images.to(
                                device=device, dtype=combo.dtype, non_blocking=True
                            )
                            batch_size = images.size(0)
                            if batch_size == 0:
                                progress_bar.update(1)
                                continue
                            remaining = num_eval_images - processed
                            if batch_size > remaining:
                                images = images[:remaining]
                                batch_size = images.size(0)
                            labels_tensor = None
                            if labels is not None and hasattr(labels, "to"):
                                labels_tensor = labels.to(
                                    device=device,
                                    dtype=torch.long,
                                    non_blocking=True,
                                )
                                if labels_tensor.size(0) > batch_size:
                                    labels_tensor = labels_tensor[:batch_size]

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
                                    raise ValueError(
                                        "Pixel classifier requires a VAE to decode latents."
                                    )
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
                            progress_bar.update(1)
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
        finally:
            if was_policy_train:
                policy.train()
            if was_generator_train:
                generator.train()
    elif accuracy_ckpt and eval_loader is None:
        print(
            "[Eval] Accuracy metric requested but no evaluation dataloader is available; skipping."
        )

    return results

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
        "log_prob_per_patch": (
            init_state["log_prob_per_patch"].detach().clone()
            if init_state.get("log_prob_per_patch") is not None
            else torch.zeros(
                init_state["mask"].shape[0],
                init_state["mask"].shape[1],
                device=init_state["mask"].device,
                dtype=torch.float32,
            )
        ),
        "policy_cache_needs_reset": False,
        "policy_cache_rewind_one": False,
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
            if (not disable_policy_cache) and policy_cache is not None:
                if bool(state.get("policy_cache_needs_reset", False)):
                    policy_cache = init_cache()
                elif bool(state.get("policy_cache_rewind_one", False)):
                    rewound = _rewind_policy_cache_one(policy_cache)
                    if not rewound:
                        policy_cache = init_cache()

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
    policy_cache_reset_flags = trajectory.get("policy_cache_reset") or []
    policy_cache_rewind_flags = trajectory.get("policy_cache_rewind") or []
    cache = init_kv_cache()
    prefix_rows_steps: List[Tensor] = []

    if condition is not None:
        condition = condition.to(device=device, dtype=torch.long)
        if condition.dim() >= 1 and condition.size(0) == total_batch:
            condition = condition[:batch]

    cache_logits: List[Tensor] = []
    with torch.no_grad():
        for t in range(steps):
            if t < len(policy_cache_reset_flags) and bool(policy_cache_reset_flags[t]):
                cache = init_kv_cache()
            elif t < len(policy_cache_rewind_flags) and bool(policy_cache_rewind_flags[t]):
                rewound = _rewind_policy_cache_one(cache)
                if not rewound:
                    cache = init_kv_cache()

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
