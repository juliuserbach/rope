"""
Visualization utilities for policy probability heatmaps on Sudoku grids.
"""

import torch
from torch import Tensor
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import numpy as np
from typing import Optional, Tuple
from pathlib import Path


def _visualize_sudoku_heatmap(
    values: Tensor,
    given_mask: Tensor,
    unavailable_mask: Optional[Tensor],
    gt_digits: Optional[Tensor],
    save_path: Optional[str],
    title: str,
    batch_idx: int,
    grid_size: int,
    figsize: Tuple[int, int],
    cmap: str,
    show_colorbar: bool,
    colorbar_label: str,
    legend_label: str,
    vmin: Optional[float],
    vmax: Optional[float],
    annotate_threshold: Optional[float],
    value_format: str,
) -> plt.Figure:
    values_sample = values[batch_idx].detach().cpu()  # (N_patches,)
    given = given_mask[batch_idx].detach().cpu().to(torch.bool)  # (N_patches,)
    unavailable = (
        unavailable_mask[batch_idx].detach().cpu().to(torch.bool)
        if unavailable_mask is not None
        else given
    )

    values_grid = values_sample.view(grid_size, grid_size).numpy()
    given_grid = given.view(grid_size, grid_size).numpy()
    unavailable_grid = unavailable.view(grid_size, grid_size).numpy()

    digits_grid = None
    if gt_digits is not None:
        digits = gt_digits[batch_idx].detach().cpu()
        if digits.dim() == 1:
            digits = digits.view(grid_size, grid_size)
        digits_grid = digits.numpy()

    fig, ax = plt.subplots(figsize=figsize)

    masked_values = np.ma.masked_where(unavailable_grid, values_grid)
    if vmin is None:
        vmin = float(masked_values.min()) if masked_values.count() else float(values_grid.min())
    if vmax is None:
        vmax = float(masked_values.max()) if masked_values.count() else float(values_grid.max())
    if vmin == vmax:
        vmin -= 1.0
        vmax += 1.0

    cmap_obj = plt.cm.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="lightgray")
    im = ax.imshow(masked_values, cmap=cmap_obj, interpolation='nearest',
                   norm=Normalize(vmin=vmin, vmax=vmax))

    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(colorbar_label, rotation=270, labelpad=20, fontsize=12)

    ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1.5)

    if grid_size == 9:
        ax.set_xticks(np.arange(-0.5, grid_size, 3), minor=False)
        ax.set_yticks(np.arange(-0.5, grid_size, 3), minor=False)
        ax.grid(which='major', color='black', linestyle='-', linewidth=3)

    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid_size):
        for j in range(grid_size):
            if given_grid[i, j]:
                digit_value = ""
                if digits_grid is not None and digits_grid[i, j] > 0:
                    digit_value = str(int(digits_grid[i, j]))
                bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white',
                                 edgecolor='black', linewidth=2, alpha=0.9)
                ax.text(j, i, digit_value, ha='center', va='center',
                       fontsize=16, fontweight='bold', color='black',
                       bbox=bbox_props)
            elif annotate_threshold is not None:
                value = values_grid[i, j]
                if abs(value) > annotate_threshold:
                    ax.text(j, i, value_format.format(value), ha='center', va='center',
                           fontsize=8, color='black', alpha=0.7)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    given_patch = mpatches.Patch(
        facecolor='white', edgecolor='black', linewidth=2, label='Given cells'
    )
    value_patch = mpatches.Patch(
        facecolor=plt.cm.get_cmap(cmap)(0.7), label=legend_label
    )
    legend_handles = [given_patch, value_patch]
    has_extra_unavailable = bool(
        np.any(np.logical_and(unavailable_grid, np.logical_not(given_grid)))
    )
    if has_extra_unavailable:
        unavailable_patch = mpatches.Patch(
            facecolor='lightgray',
            edgecolor='none',
            label='Unavailable cells',
        )
        legend_handles.insert(1, unavailable_patch)
    ax.legend(
        handles=legend_handles,
        loc='upper left',
        bbox_to_anchor=(0, -0.05),
        ncol=len(legend_handles),
        fontsize=10,
    )

    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap to {save_path}")

    return fig


def visualize_sudoku_policy_heatmap(
    policy_probs: Tensor,
    given_mask: Tensor,
    unavailable_mask: Optional[Tensor] = None,
    gt_digits: Optional[Tensor] = None,
    save_path: Optional[str] = None,
    title: str = "Policy Probability Heatmap (First Iteration)",
    batch_idx: int = 0,
    grid_size: int = 9,
    figsize: Tuple[int, int] = (10, 10),
    cmap: str = "YlOrRd",
    show_colorbar: bool = True,
) -> plt.Figure:
    """
    Visualize policy probability heatmap on a Sudoku grid.

    Args:
        policy_probs: Policy action probabilities (B, N_patches) where N_patches = grid_size^2
        given_mask: Boolean mask indicating which cells are givens (B, N_patches)
        unavailable_mask: Optional mask for cells that should be hidden from the heatmap
                         (e.g. givens + already-filled cells at a sampled timestep)
        gt_digits: Optional ground truth digits (B, grid_size, grid_size) or (B, N_patches)
                   Values should be 1-9 for digits, 0 for empty
        save_path: Optional path to save the figure
        title: Title for the plot
        batch_idx: Which sample in batch to visualize
        grid_size: Size of Sudoku grid (default: 9 for 9x9)
        figsize: Figure size
        cmap: Colormap for heatmap
        show_colorbar: Whether to show colorbar

    Returns:
        matplotlib Figure object
    """
    return _visualize_sudoku_heatmap(
        values=policy_probs,
        given_mask=given_mask,
        unavailable_mask=unavailable_mask,
        gt_digits=gt_digits,
        save_path=save_path,
        title=title,
        batch_idx=batch_idx,
        grid_size=grid_size,
        figsize=figsize,
        cmap=cmap,
        show_colorbar=show_colorbar,
        colorbar_label="Policy Probability",
        legend_label="Policy probabilities",
        vmin=0.0,
        vmax=float(policy_probs[batch_idx].detach().max().cpu()),
        annotate_threshold=0.01,
        value_format="{:.3f}",
    )


def visualize_sudoku_value_heatmap(
    values: Tensor,
    given_mask: Tensor,
    unavailable_mask: Optional[Tensor] = None,
    gt_digits: Optional[Tensor] = None,
    save_path: Optional[str] = None,
    title: str = "Heatmap",
    batch_idx: int = 0,
    grid_size: int = 9,
    figsize: Tuple[int, int] = (10, 10),
    cmap: str = "YlOrRd",
    show_colorbar: bool = True,
    colorbar_label: str = "Value",
    legend_label: str = "Values",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    annotate_threshold: Optional[float] = None,
    value_format: str = "{:.3f}",
) -> plt.Figure:
    """
    Visualize a generic value heatmap on a Sudoku grid.
    """
    return _visualize_sudoku_heatmap(
        values=values,
        given_mask=given_mask,
        unavailable_mask=unavailable_mask,
        gt_digits=gt_digits,
        save_path=save_path,
        title=title,
        batch_idx=batch_idx,
        grid_size=grid_size,
        figsize=figsize,
        cmap=cmap,
        show_colorbar=show_colorbar,
        colorbar_label=colorbar_label,
        legend_label=legend_label,
        vmin=vmin,
        vmax=vmax,
        annotate_threshold=annotate_threshold,
        value_format=value_format,
    )


def visualize_policy_evolution(
    policy_probs_list: list[Tensor],
    given_mask: Tensor,
    gt_digits: Optional[Tensor] = None,
    save_path: Optional[str] = None,
    batch_idx: int = 0,
    grid_size: int = 9,
    max_steps: int = 4,
    figsize: Tuple[int, int] = (20, 5),
) -> plt.Figure:
    """
    Visualize how policy probabilities evolve over multiple timesteps.

    Args:
        policy_probs_list: List of policy probabilities at different timesteps [(B, N_patches), ...]
        given_mask: Boolean mask for given cells (B, N_patches)
        gt_digits: Optional ground truth digits (B, grid_size, grid_size)
        save_path: Optional path to save figure
        batch_idx: Which sample in batch to visualize
        grid_size: Sudoku grid size
        max_steps: Maximum number of timesteps to show
        figsize: Figure size

    Returns:
        matplotlib Figure object
    """
    num_steps = min(len(policy_probs_list), max_steps)

    fig, axes = plt.subplots(1, num_steps, figsize=figsize)
    if num_steps == 1:
        axes = [axes]

    for step_idx, (ax, probs) in enumerate(zip(axes, policy_probs_list[:num_steps])):
        probs_sample = probs[batch_idx].detach().cpu()
        given = given_mask[batch_idx].detach().cpu()

        probs_grid = probs_sample.view(grid_size, grid_size).numpy()
        given_grid = given.view(grid_size, grid_size).numpy()

        # Get digits if available
        digits_grid = None
        if gt_digits is not None:
            digits = gt_digits[batch_idx].detach().cpu()
            if digits.dim() == 1:
                digits = digits.view(grid_size, grid_size)
            digits_grid = digits.numpy()

        # Create masked heatmap
        masked_probs = np.ma.masked_where(given_grid, probs_grid)

        # Plot
        im = ax.imshow(masked_probs, cmap='YlOrRd', interpolation='nearest',
                      norm=Normalize(vmin=0, vmax=1.0))

        # Grid lines
        ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

        if grid_size == 9:
            ax.set_xticks(np.arange(-0.5, grid_size, 3), minor=False)
            ax.set_yticks(np.arange(-0.5, grid_size, 3), minor=False)
            ax.grid(which='major', color='black', linestyle='-', linewidth=2)

        ax.set_xticks([])
        ax.set_yticks([])

        # Add given digits
        for i in range(grid_size):
            for j in range(grid_size):
                if given_grid[i, j] and digits_grid is not None and digits_grid[i, j] > 0:
                    bbox_props = dict(boxstyle='round,pad=0.2', facecolor='white',
                                     edgecolor='black', linewidth=1.5, alpha=0.9)
                    ax.text(j, i, str(int(digits_grid[i, j])), ha='center', va='center',
                           fontsize=12, fontweight='bold', bbox=bbox_props)

        ax.set_title(f'Step {step_idx}', fontsize=12, fontweight='bold')

    fig.suptitle('Policy Probability Evolution', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved policy evolution to {save_path}")

    return fig


def log_policy_heatmap_wandb(
    policy_probs: Tensor,
    given_mask: Tensor,
    gt_digits: Optional[Tensor] = None,
    step: int = 0,
    batch_idx: int = 0,
    grid_size: int = 9,
) -> plt.Figure:
    """
    Create a policy heatmap figure for logging to wandb.

    Args:
        policy_probs: Policy probabilities (B, N_patches)
        given_mask: Given cells mask (B, N_patches)
        gt_digits: Ground truth digits (B, grid_size, grid_size) or (B, N_patches)
        step: Training step number
        batch_idx: Which batch sample to visualize
        grid_size: Sudoku grid size

    Returns:
        matplotlib Figure ready for wandb.log({"policy_heatmap": wandb.Image(fig)})
    """
    fig = visualize_sudoku_policy_heatmap(
        policy_probs=policy_probs,
        given_mask=given_mask,
        gt_digits=gt_digits,
        title=f"Policy Heatmap - Step {step}",
        batch_idx=batch_idx,
        grid_size=grid_size,
        save_path=None,  # Don't save to disk
    )
    return fig
