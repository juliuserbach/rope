# Policy Visualization Integration Guide

This guide shows how to integrate policy probability heatmap visualizations into your training loop.

## Files Created

1. **`src/visualize_policy.py`** - Core visualization functions
2. **`src/policy_visualization_hook.py`** - Training integration helpers
3. **`examples/visualize_policy_example.py`** - Standalone examples

## Quick Start: Test the Visualization

First, test the visualization works independently:

```bash
cd /home/erbachj/scratch2/projects/kosmos
python examples/visualize_policy_example.py
```

This will create example heatmaps in `outputs/` directory.

## Integration Option 1: Simple (Manual Capture)

Add visualization at specific training intervals without modifying `collect_episode()`.

### Step 1: Add imports at the top of `train_policy.py`

```python
# Add after existing imports
from src.visualize_policy import visualize_sudoku_policy_heatmap
import matplotlib.pyplot as plt
```

### Step 2: Add visualization logging in the training loop

Add this code **after line 1906** (right after `collect_episode()` call):

```python
        # After: trajectory = collect_episode(...)

        # Visualize policy probabilities every N steps
        VISUALIZATION_INTERVAL = 500  # Adjust as needed
        if update_idx % VISUALIZATION_INTERVAL == 0 or update_idx == 1:
            # Get first iteration data from trajectory
            init_state = trajectory.get("init_state", {})
            given_mask = init_state.get("given_mask")  # (B, N_patches)
            gt_digits = init_state.get("gt_digits")    # (B, 9, 9) or None

            if given_mask is not None:
                # Get first iteration's policy output
                history = trajectory["histories"][0]        # (B, L, dim_patch)
                history_idx = trajectory["history_idx"][0]  # (B, L)
                mask = trajectory["masks"][0]               # (B, N_patches)
                condition = trajectory.get("conditions", [None])[0] if "conditions" in trajectory else None

                # Run policy forward to get probabilities
                with torch.no_grad():
                    policy_out = policy(history, history_idx, mask, condition, cache=None)
                    dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
                    policy_probs = dist.probs  # (B, N_patches)

                # Create visualization
                try:
                    viz_fig = visualize_sudoku_policy_heatmap(
                        policy_probs=policy_probs,
                        given_mask=given_mask,
                        gt_digits=gt_digits,
                        batch_idx=0,
                        grid_size=9,
                        title=f"Policy Heatmap - Step {update_idx}",
                        save_path=f"outputs/policy_viz/heatmap_step_{update_idx:06d}.png",
                    )

                    # Log to wandb if available
                    if wandb_run is not None and is_rank0(rank):
                        import wandb
                        wandb.log({
                            "policy_viz/first_iteration_heatmap": wandb.Image(viz_fig)
                        }, step=update_idx)

                    plt.close(viz_fig)
                    print(f"✓ Saved policy visualization for step {update_idx}")

                except Exception as e:
                    print(f"Warning: Failed to create policy visualization: {e}")
```

### Step 3: Create output directory

```bash
mkdir -p outputs/policy_viz
```

### Step 4: Run training

```bash
python train_policy.py
```

Visualizations will be saved to `outputs/policy_viz/` and logged to wandb.

---

## Integration Option 2: Advanced (With Evolution Tracking)

Track how policy probabilities evolve over the first few timesteps.

### Modify the code from Option 1 to also track evolution:

```python
        # Visualize policy probabilities every N steps
        VISUALIZATION_INTERVAL = 500
        if update_idx % VISUALIZATION_INTERVAL == 0 or update_idx == 1:
            init_state = trajectory.get("init_state", {})
            given_mask = init_state.get("given_mask")
            gt_digits = init_state.get("gt_digits")

            if given_mask is not None:
                # Collect probabilities for first 4 timesteps
                policy_probs_list = []
                max_viz_steps = min(4, len(trajectory["histories"]))

                with torch.no_grad():
                    for t_idx in range(max_viz_steps):
                        history = trajectory["histories"][t_idx]
                        history_idx = trajectory["history_idx"][t_idx]
                        mask = trajectory["masks"][t_idx]
                        condition = (
                            trajectory.get("conditions", [None])[t_idx]
                            if "conditions" in trajectory else None
                        )

                        policy_out = policy(history, history_idx, mask, condition, cache=None)
                        dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
                        policy_probs_list.append(dist.probs.detach().clone())

                try:
                    # Single heatmap (first iteration)
                    from src.visualize_policy import visualize_sudoku_policy_heatmap, visualize_policy_evolution

                    viz_fig = visualize_sudoku_policy_heatmap(
                        policy_probs=policy_probs_list[0],
                        given_mask=given_mask,
                        gt_digits=gt_digits,
                        batch_idx=0,
                        grid_size=9,
                        title=f"Policy Heatmap - Step {update_idx}",
                        save_path=f"outputs/policy_viz/heatmap_step_{update_idx:06d}.png",
                    )

                    # Evolution figure (first 4 timesteps)
                    evo_fig = visualize_policy_evolution(
                        policy_probs_list=policy_probs_list,
                        given_mask=given_mask,
                        gt_digits=gt_digits,
                        batch_idx=0,
                        grid_size=9,
                        max_steps=4,
                        save_path=f"outputs/policy_viz/evolution_step_{update_idx:06d}.png",
                    )

                    # Log to wandb
                    if wandb_run is not None and is_rank0(rank):
                        import wandb
                        wandb.log({
                            "policy_viz/first_iteration_heatmap": wandb.Image(viz_fig),
                            "policy_viz/evolution_4steps": wandb.Image(evo_fig),
                        }, step=update_idx)

                    plt.close(viz_fig)
                    plt.close(evo_fig)
                    print(f"✓ Saved policy visualizations for step {update_idx}")

                except Exception as e:
                    print(f"Warning: Failed to create visualizations: {e}")
```

---

## Configuration Options

### Adjust Visualization Frequency

```python
VISUALIZATION_INTERVAL = 100   # Visualize every 100 steps (frequent)
VISUALIZATION_INTERVAL = 500   # Visualize every 500 steps (moderate)
VISUALIZATION_INTERVAL = 1000  # Visualize every 1000 steps (sparse)
```

### Visualize Multiple Samples

To see different samples from the batch:

```python
# Inside the visualization code, create multiple figures
for batch_idx in range(min(4, policy_probs.shape[0])):  # First 4 samples
    viz_fig = visualize_sudoku_policy_heatmap(
        policy_probs=policy_probs,
        given_mask=given_mask,
        gt_digits=gt_digits,
        batch_idx=batch_idx,
        title=f"Policy Heatmap - Step {update_idx}, Sample {batch_idx}",
        save_path=f"outputs/policy_viz/heatmap_step_{update_idx:06d}_sample_{batch_idx}.png",
    )

    if wandb_run is not None and is_rank0(rank):
        import wandb
        wandb.log({
            f"policy_viz/sample_{batch_idx}_heatmap": wandb.Image(viz_fig)
        }, step=update_idx)

    plt.close(viz_fig)
```

### Customize Appearance

```python
viz_fig = visualize_sudoku_policy_heatmap(
    policy_probs=policy_probs,
    given_mask=given_mask,
    gt_digits=gt_digits,
    batch_idx=0,
    grid_size=9,
    figsize=(12, 12),          # Larger figure
    cmap="viridis",            # Different colormap (try: "YlOrRd", "Blues", "plasma")
    show_colorbar=True,        # Show/hide colorbar
    title="Custom Title",
)
```

---

## Troubleshooting

### Issue: "No module named 'src.visualize_policy'"

**Solution:** Make sure you're running from the project root directory:
```bash
cd /home/erbachj/scratch2/projects/kosmos
python train_policy.py
```

### Issue: "gt_digits is None"

**Solution:** The visualization will still work, it just won't show the digit values. Make sure your environment is setting `gt_digits` in the state:
```python
# In src/env.py, ensure gt_digits is returned in state
state["gt_digits"] = self.gt_digits  # Should be shape (B, 9, 9)
```

### Issue: Visualization slows down training

**Solution:** Reduce visualization frequency or disable it:
```python
VISUALIZATION_INTERVAL = 1000  # Less frequent
# Or disable:
# if False:  # Disable visualization temporarily
```

### Issue: Out of memory errors

**Solution:** Close figures immediately and reduce batch size for visualization:
```python
plt.close(viz_fig)  # Always close after logging
plt.close('all')    # Close all figures periodically
```

---

## Expected Output

### First Iteration Heatmap
- **White boxes with black borders**: Given cells (clue digits)
- **Colored heatmap**: Policy probabilities for missing cells
- **Darker red = higher probability**: Policy wants to generate this patch first

### Evolution Heatmap
- Shows how probabilities change over first 4 timesteps
- Helps understand if policy has consistent preferences or changes dynamically

---

## Example WandB Dashboard

After integration, you'll see in WandB:
- `policy_viz/first_iteration_heatmap` - Heatmap at each logging interval
- `policy_viz/evolution_4steps` - Evolution over timesteps
- Compare across training steps to see if policy learns structured orderings

---

## Additional Analysis

### Save Probabilities for Later Analysis

```python
# Save probability distributions
torch.save({
    'policy_probs': policy_probs.cpu(),
    'given_mask': given_mask.cpu(),
    'gt_digits': gt_digits.cpu() if gt_digits is not None else None,
    'step': update_idx,
}, f'outputs/policy_viz/probs_step_{update_idx:06d}.pt')
```

### Analyze Ordering Patterns

```python
# Find which patches have highest probability at first iteration
first_probs = policy_probs[0].cpu()  # First sample
given = given_mask[0].cpu()
first_probs[given] = 0  # Mask out givens

# Top 5 patches policy wants to generate first
top_indices = torch.topk(first_probs, k=5).indices
print(f"Policy prefers to generate patches: {top_indices.tolist()}")
print(f"  (Row, Col): {[(i//9, i%9) for i in top_indices.tolist()]}")
```

---

## Contact & Support

If you encounter issues, check:
1. Example script works: `python examples/visualize_policy_example.py`
2. Output directory exists: `mkdir -p outputs/policy_viz`
3. Dependencies installed: matplotlib should be available in your environment
