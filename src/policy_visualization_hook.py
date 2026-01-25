"""
Integration hook for adding policy visualization to training loop.

Usage in train_policy.py:
    from src.policy_visualization_hook import add_policy_visualization_logging

    # After collect_episode() call:
    trajectory, viz_data = add_policy_visualization_logging(
        env, policy, device, given_ratio, group_size
    )

    # Then in wandb logging section:
    if viz_data is not None and use_wandb:
        import wandb
        wandb.log({
            "policy_heatmap": wandb.Image(viz_data["heatmap_fig"]),
            "step": global_step
        })
        plt.close(viz_data["heatmap_fig"])
"""

import torch
from torch import Tensor
from typing import Dict, Any, Optional, Tuple
import matplotlib.pyplot as plt

from src.visualize_policy import (
    visualize_sudoku_policy_heatmap,
    visualize_policy_evolution,
)


def collect_episode_with_visualization(
    env,
    policy,
    device: torch.device,
    given_ratio: float = 0.0,
    group_size: int = 1,
    visualize: bool = True,
    grid_size: int = 9,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Wrapper around collect_episode that also captures visualization data.

    Returns:
        trajectory: Standard trajectory dict
        viz_data: Dict containing visualization figures and data, or None if visualize=False
    """
    from train_policy import collect_episode

    # Store first iteration policy probs
    first_iter_probs = None
    first_iter_given_mask = None
    first_iter_gt_digits = None
    policy_probs_history = []

    if visualize:
        # Monkey-patch the policy forward to capture first iteration
        original_forward = policy.forward

        iteration_count = [0]  # Use list to allow modification in closure

        def forward_with_capture(*args, **kwargs):
            output = original_forward(*args, **kwargs)

            # Extract distribution and probabilities
            if isinstance(output, tuple):
                dist = output[0]
            else:
                dist = output

            # Store probabilities
            probs = dist.probs  # (B, N_patches)
            policy_probs_history.append(probs.detach().clone())

            iteration_count[0] += 1
            return output

        # Replace forward method temporarily
        policy.forward = forward_with_capture

    # Run standard collect_episode
    trajectory = collect_episode(env, policy, device, given_ratio, group_size)

    # Restore original forward
    if visualize:
        policy.forward = original_forward

    # Create visualization data
    viz_data = None
    if visualize and len(policy_probs_history) > 0:
        init_state = trajectory["init_state"]

        # Get first iteration data
        first_iter_probs = policy_probs_history[0]  # (B, N_patches)
        first_iter_given_mask = init_state["given_mask"]  # (B, N_patches)
        first_iter_gt_digits = init_state.get("gt_digits")  # (B, grid_size, grid_size) or None

        # Create heatmap figure
        try:
            heatmap_fig = visualize_sudoku_policy_heatmap(
                policy_probs=first_iter_probs,
                given_mask=first_iter_given_mask,
                gt_digits=first_iter_gt_digits,
                batch_idx=0,
                grid_size=grid_size,
                title="Policy Probability Heatmap (First Iteration)",
                save_path=None,
            )

            # Optionally create evolution figure (first 4 steps)
            evolution_fig = None
            if len(policy_probs_history) > 1:
                evolution_fig = visualize_policy_evolution(
                    policy_probs_list=policy_probs_history,
                    given_mask=first_iter_given_mask,
                    gt_digits=first_iter_gt_digits,
                    batch_idx=0,
                    grid_size=grid_size,
                    max_steps=min(4, len(policy_probs_history)),
                )

            viz_data = {
                "heatmap_fig": heatmap_fig,
                "evolution_fig": evolution_fig,
                "first_iter_probs": first_iter_probs,
                "policy_probs_history": policy_probs_history,
            }
        except Exception as e:
            print(f"Warning: Failed to create visualization: {e}")
            viz_data = None

    return trajectory, viz_data


def add_policy_visualization_to_wandb(
    viz_data: Optional[Dict[str, Any]],
    wandb_module,
    step: int,
    log_evolution: bool = False,
) -> None:
    """
    Log visualization figures to wandb.

    Args:
        viz_data: Visualization data from collect_episode_with_visualization
        wandb_module: The wandb module (import wandb)
        step: Current training step
        log_evolution: Whether to also log the evolution figure
    """
    if viz_data is None:
        return

    log_dict = {}

    if "heatmap_fig" in viz_data and viz_data["heatmap_fig"] is not None:
        log_dict["policy_viz/first_iteration_heatmap"] = wandb_module.Image(
            viz_data["heatmap_fig"]
        )

    if log_evolution and "evolution_fig" in viz_data and viz_data["evolution_fig"] is not None:
        log_dict["policy_viz/probability_evolution"] = wandb_module.Image(
            viz_data["evolution_fig"]
        )

    if log_dict:
        wandb_module.log(log_dict, step=step)

    # Close figures to free memory
    if viz_data.get("heatmap_fig") is not None:
        plt.close(viz_data["heatmap_fig"])
    if viz_data.get("evolution_fig") is not None:
        plt.close(viz_data["evolution_fig"])


def save_policy_heatmaps_to_disk(
    viz_data: Optional[Dict[str, Any]],
    output_dir: str,
    step: int,
) -> None:
    """
    Save visualization figures to disk.

    Args:
        viz_data: Visualization data from collect_episode_with_visualization
        output_dir: Directory to save figures
        step: Current training step
    """
    from pathlib import Path

    if viz_data is None:
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if "heatmap_fig" in viz_data and viz_data["heatmap_fig"] is not None:
        heatmap_path = output_path / f"policy_heatmap_step_{step:06d}.png"
        viz_data["heatmap_fig"].savefig(heatmap_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap to {heatmap_path}")

    if "evolution_fig" in viz_data and viz_data["evolution_fig"] is not None:
        evolution_path = output_path / f"policy_evolution_step_{step:06d}.png"
        viz_data["evolution_fig"].savefig(evolution_path, dpi=150, bbox_inches='tight')
        print(f"Saved evolution to {evolution_path}")
