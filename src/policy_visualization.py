"""Policy rollout visualization and prefill helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch import Tensor
from torchvision import transforms
import wandb

from src.combined_generator import CombinedGenerator
from src.policy import PointerPlanner
from src.utils import decode, prefill_sudoku_history
from src.vae import AutoencoderKL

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

