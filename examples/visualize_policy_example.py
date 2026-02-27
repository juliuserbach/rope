"""
Example script showing how to visualize policy probabilities on Sudoku grids.

This demonstrates the visualization on a simple example without needing the full training setup.
"""

import torch
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualize_policy import (
    visualize_sudoku_policy_heatmap,
    visualize_policy_evolution,
)


def create_example_data(batch_size: int = 4, grid_size: int = 9):
    """Create example data for visualization."""
    n_patches = grid_size * grid_size

    # Create random policy probabilities (softmax over available actions)
    logits = torch.randn(batch_size, n_patches)

    # Create given mask (e.g., 30 given clues)
    given_mask = torch.zeros(batch_size, n_patches, dtype=torch.bool)
    for b in range(batch_size):
        # Randomly select 30 cells as givens
        given_indices = torch.randperm(n_patches)[:30]
        given_mask[b, given_indices] = True

    # Mask out given cells in logits and compute probabilities
    logits_masked = logits.clone()
    logits_masked[given_mask] = float('-inf')
    policy_probs = torch.softmax(logits_masked, dim=-1)

    # Create example ground truth digits (1-9)
    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    return policy_probs, given_mask, gt_digits


def example_single_heatmap():
    """Example: Visualize a single policy heatmap."""
    print("Creating single policy heatmap...")

    policy_probs, given_mask, gt_digits = create_example_data(batch_size=4)

    fig = visualize_sudoku_policy_heatmap(
        policy_probs=policy_probs,
        given_mask=given_mask,
        gt_digits=gt_digits,
        batch_idx=0,
        save_path="outputs/example_policy_heatmap.png",
        title="Example: Policy Probability Heatmap (First Iteration)",
    )

    plt.show()
    print("✓ Single heatmap example complete")


def example_evolution_heatmaps():
    """Example: Visualize policy evolution over multiple steps."""
    print("Creating policy evolution visualization...")

    # Create policy probs for 4 timesteps
    # Note: In reality, the action space shrinks each timestep
    # Here we just simulate with different random distributions
    batch_size = 2
    grid_size = 9
    n_steps = 4

    policy_probs_list = []
    for step in range(n_steps):
        probs, given_mask, gt_digits = create_example_data(batch_size, grid_size)
        policy_probs_list.append(probs)

    fig = visualize_policy_evolution(
        policy_probs_list=policy_probs_list,
        given_mask=given_mask,
        gt_digits=gt_digits,
        batch_idx=0,
        save_path="outputs/example_policy_evolution.png",
        max_steps=4,
    )

    plt.show()
    print("✓ Evolution heatmap example complete")


def example_multiple_samples():
    """Example: Visualize multiple samples from a batch."""
    print("Creating heatmaps for multiple samples...")

    policy_probs, given_mask, gt_digits = create_example_data(batch_size=4)

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()

    for idx in range(4):
        plt.sca(axes[idx])

        # Create individual heatmap for each sample
        visualize_sudoku_policy_heatmap(
            policy_probs=policy_probs,
            given_mask=given_mask,
            gt_digits=gt_digits,
            batch_idx=idx,
            title=f"Sample {idx}",
            show_colorbar=False,
        )

    plt.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    plt.savefig("outputs/example_batch_heatmaps.png", dpi=150, bbox_inches='tight')
    plt.show()

    print("✓ Batch heatmap example complete")


def example_with_real_policy_output():
    """
    Example showing how to integrate with actual policy output.
    This simulates the structure you'd get from your policy network.
    """
    print("Simulating integration with real policy...")

    batch_size = 8
    grid_size = 9
    n_patches = grid_size * grid_size

    # Simulate policy output (this is what you'd get from policy.forward())
    # In your actual code, this comes from:
    #   policy_out = policy(history, history_idx, mask, condition, cache=cache)
    #   dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
    #   probs = dist.probs  # (B, N_patches)

    class MockDistribution:
        def __init__(self, probs):
            self.probs = probs

    # Create mock policy output
    logits = torch.randn(batch_size, n_patches)
    given_mask = torch.rand(batch_size, n_patches) < 0.3  # 30% given cells

    # Mask givens
    logits_masked = logits.clone()
    logits_masked[given_mask] = float('-inf')
    policy_probs = torch.softmax(logits_masked, dim=-1)

    # Create distribution (simulating what you'd get from policy)
    dist = MockDistribution(policy_probs)

    # Ground truth
    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    # Now visualize (this is what you'd do in your training loop)
    fig = visualize_sudoku_policy_heatmap(
        policy_probs=dist.probs,  # Extract probs from distribution
        given_mask=given_mask,
        gt_digits=gt_digits,
        batch_idx=0,
        title="Policy Output Visualization (Training Step 1000)",
        save_path="outputs/example_real_policy.png",
    )

    plt.show()
    print("✓ Real policy integration example complete")
    print("\nIn your training code, you would do:")
    print("  policy_out = policy(history, history_idx, mask, condition)")
    print("  dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out")
    print("  fig = visualize_sudoku_policy_heatmap(")
    print("      policy_probs=dist.probs,")
    print("      given_mask=state['given_mask'],")
    print("      gt_digits=state.get('gt_digits'),")
    print("      batch_idx=0,")
    print("  )")


if __name__ == "__main__":
    print("=" * 60)
    print("Policy Visualization Examples")
    print("=" * 60)
    print()

    # Create output directory
    Path("outputs").mkdir(exist_ok=True)

    # Run examples
    example_single_heatmap()
    print()

    example_evolution_heatmaps()
    print()

    example_multiple_samples()
    print()

    example_with_real_policy_output()
    print()

    print("=" * 60)
    print("All examples complete!")
    print("Check the 'outputs/' directory for saved figures.")
    print("=" * 60)
