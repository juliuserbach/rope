#!/usr/bin/env python3
"""
Quick test to verify policy visualization is working correctly.
Run this before integrating into training loop.
"""

import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

# Test imports
try:
    from src.visualize_policy import (
        visualize_sudoku_policy_heatmap,
        visualize_policy_evolution,
    )
    print("✓ Successfully imported visualization functions")
except ImportError as e:
    print(f"✗ Failed to import visualization functions: {e}")
    exit(1)


def test_basic_heatmap():
    """Test basic heatmap creation."""
    print("\n" + "="*60)
    print("Test 1: Basic Heatmap")
    print("="*60)

    # Create test data
    batch_size = 2
    grid_size = 9
    n_patches = grid_size * grid_size

    # Random probabilities
    logits = torch.randn(batch_size, n_patches)
    given_mask = torch.zeros(batch_size, n_patches, dtype=torch.bool)
    given_mask[:, :20] = True  # First 20 patches are given

    # Mask givens and compute probabilities
    logits_masked = logits.clone()
    logits_masked[given_mask] = float('-inf')
    policy_probs = torch.softmax(logits_masked, dim=-1)

    # Ground truth digits
    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    # Create visualization
    try:
        fig = visualize_sudoku_policy_heatmap(
            policy_probs=policy_probs,
            given_mask=given_mask,
            gt_digits=gt_digits,
            batch_idx=0,
            save_path="test_outputs/test_basic_heatmap.png",
        )
        plt.close(fig)
        print("✓ Basic heatmap created successfully")
        print("  Saved to: test_outputs/test_basic_heatmap.png")
        return True
    except Exception as e:
        print(f"✗ Failed to create basic heatmap: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_no_gt_digits():
    """Test heatmap without ground truth digits."""
    print("\n" + "="*60)
    print("Test 2: Heatmap Without GT Digits")
    print("="*60)

    batch_size = 2
    grid_size = 9
    n_patches = grid_size * grid_size

    logits = torch.randn(batch_size, n_patches)
    given_mask = torch.rand(batch_size, n_patches) < 0.3
    logits_masked = logits.clone()
    logits_masked[given_mask] = float('-inf')
    policy_probs = torch.softmax(logits_masked, dim=-1)

    try:
        fig = visualize_sudoku_policy_heatmap(
            policy_probs=policy_probs,
            given_mask=given_mask,
            gt_digits=None,  # No digits
            batch_idx=0,
            save_path="test_outputs/test_no_digits.png",
        )
        plt.close(fig)
        print("✓ Heatmap without GT digits created successfully")
        print("  Saved to: test_outputs/test_no_digits.png")
        return True
    except Exception as e:
        print(f"✗ Failed to create heatmap without digits: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evolution():
    """Test evolution visualization."""
    print("\n" + "="*60)
    print("Test 3: Evolution Visualization")
    print("="*60)

    batch_size = 2
    grid_size = 9
    n_patches = grid_size * grid_size
    n_steps = 4

    # Create probabilities for multiple steps
    policy_probs_list = []
    for _ in range(n_steps):
        logits = torch.randn(batch_size, n_patches)
        given_mask = torch.rand(batch_size, n_patches) < 0.3
        logits_masked = logits.clone()
        logits_masked[given_mask] = float('-inf')
        probs = torch.softmax(logits_masked, dim=-1)
        policy_probs_list.append(probs)

    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    try:
        fig = visualize_policy_evolution(
            policy_probs_list=policy_probs_list,
            given_mask=given_mask,
            gt_digits=gt_digits,
            batch_idx=0,
            save_path="test_outputs/test_evolution.png",
        )
        plt.close(fig)
        print("✓ Evolution visualization created successfully")
        print("  Saved to: test_outputs/test_evolution.png")
        return True
    except Exception as e:
        print(f"✗ Failed to create evolution visualization: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_extreme_probabilities():
    """Test with extreme probability distributions."""
    print("\n" + "="*60)
    print("Test 4: Extreme Probabilities")
    print("="*60)

    batch_size = 2
    grid_size = 9
    n_patches = grid_size * grid_size

    # Create extreme distribution (one very high prob)
    policy_probs = torch.zeros(batch_size, n_patches)
    policy_probs[:, 40] = 0.9  # Very high prob for patch 40
    policy_probs[:, :39] = 0.1 / 39  # Distribute rest
    policy_probs[:, 41:] = 0.1 / (n_patches - 41)

    given_mask = torch.zeros(batch_size, n_patches, dtype=torch.bool)
    given_mask[:, :20] = True
    policy_probs[given_mask] = 0.0  # Zero out givens

    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    try:
        fig = visualize_sudoku_policy_heatmap(
            policy_probs=policy_probs,
            given_mask=given_mask,
            gt_digits=gt_digits,
            batch_idx=0,
            save_path="test_outputs/test_extreme_probs.png",
        )
        plt.close(fig)
        print("✓ Extreme probabilities handled successfully")
        print("  Saved to: test_outputs/test_extreme_probs.png")
        return True
    except Exception as e:
        print(f"✗ Failed with extreme probabilities: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_wandb_compatible():
    """Test wandb compatibility."""
    print("\n" + "="*60)
    print("Test 5: WandB Compatibility")
    print("="*60)

    batch_size = 2
    grid_size = 9
    n_patches = grid_size * grid_size

    logits = torch.randn(batch_size, n_patches)
    given_mask = torch.rand(batch_size, n_patches) < 0.3
    logits_masked = logits.clone()
    logits_masked[given_mask] = float('-inf')
    policy_probs = torch.softmax(logits_masked, dim=-1)
    gt_digits = torch.randint(1, 10, (batch_size, grid_size, grid_size))

    try:
        # Create figure without saving
        fig = visualize_sudoku_policy_heatmap(
            policy_probs=policy_probs,
            given_mask=given_mask,
            gt_digits=gt_digits,
            batch_idx=0,
            save_path=None,  # Don't save
        )

        # Simulate wandb logging (without actually importing wandb)
        # In real usage: wandb.log({"heatmap": wandb.Image(fig)})
        print("✓ Figure created without saving (WandB compatible)")

        plt.close(fig)
        return True
    except Exception as e:
        print(f"✗ WandB compatibility test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Policy Visualization Test Suite")
    print("="*60)

    # Create output directory
    Path("test_outputs").mkdir(exist_ok=True)

    # Run tests
    tests = [
        test_basic_heatmap,
        test_no_gt_digits,
        test_evolution,
        test_extreme_probabilities,
        test_wandb_compatible,
    ]

    results = []
    for test in tests:
        results.append(test())

    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n✓ All tests passed! Visualization is ready to use.")
        print("\nNext steps:")
        print("1. Check test_outputs/ directory for example visualizations")
        print("2. Follow VISUALIZATION_INTEGRATION.md to integrate into training")
        print("3. Or run: python examples/visualize_policy_example.py")
    else:
        print(f"\n✗ {total - passed} test(s) failed. Please check errors above.")

    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
