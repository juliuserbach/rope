# Quick Start: Policy Heatmap Visualization

Your policy visualization is ready to use! ✓

## What Was Created

1. **Core visualization library**: `src/visualize_policy.py`
2. **Training integration helpers**: `src/policy_visualization_hook.py`
3. **Example scripts**: `examples/visualize_policy_example.py`
4. **Test suite**: `test_visualization.py` (✓ All tests passed)
5. **Integration guide**: `VISUALIZATION_INTEGRATION.md`

## Test Results

All 5 tests passed! Sample visualizations created in `test_outputs/`:
- `test_basic_heatmap.png` - Basic heatmap with given digits
- `test_no_digits.png` - Heatmap without digit labels
- `test_evolution.png` - Evolution over 4 timesteps
- `test_extreme_probs.png` - Handles extreme probability distributions

## Quick Integration (Copy-Paste)

Add this to `train_policy.py` after line 1906 (right after `collect_episode()` call):

```python
# === POLICY VISUALIZATION ===
from src.visualize_policy import visualize_sudoku_policy_heatmap
import matplotlib.pyplot as plt

VISUALIZATION_INTERVAL = 500  # Adjust frequency

if update_idx % VISUALIZATION_INTERVAL == 0 or update_idx == 1:
    init_state = trajectory.get("init_state", {})
    given_mask = init_state.get("given_mask")
    gt_digits = init_state.get("gt_digits")

    if given_mask is not None:
        # Get first iteration's policy output
        history = trajectory["histories"][0]
        history_idx = trajectory["history_idx"][0]
        mask = trajectory["masks"][0]
        condition = trajectory.get("conditions", [None])[0] if "conditions" in trajectory else None

        with torch.no_grad():
            policy_out = policy(history, history_idx, mask, condition, cache=None)
            dist = policy_out[0] if isinstance(policy_out, tuple) else policy_out
            policy_probs = dist.probs

        try:
            viz_fig = visualize_sudoku_policy_heatmap(
                policy_probs=policy_probs,
                given_mask=given_mask,
                gt_digits=gt_digits,
                batch_idx=0,
                title=f"Policy Heatmap - Step {update_idx}",
                save_path=f"outputs/policy_viz/heatmap_step_{update_idx:06d}.png",
            )

            # Log to wandb
            if wandb_run is not None and is_rank0(rank):
                import wandb
                wandb.log({"policy_viz/heatmap": wandb.Image(viz_fig)}, step=update_idx)

            plt.close(viz_fig)
        except Exception as e:
            print(f"Warning: Visualization failed: {e}")
# === END VISUALIZATION ===
```

## What You'll See

**Heatmap Visualization:**
- **White boxes** = Given cells (clue digits shown)
- **Red heatmap** = Policy probabilities for missing cells
- **Darker red** = Higher probability (policy wants to generate this patch first)

**Interpretation:**
- If policy shows **uniform probabilities** → Not learning ordering structure
- If policy shows **peaked probabilities** → Learning to prefer certain patches first
- Track how probabilities change over training steps

## Usage Examples

### 1. Standalone Test
```bash
python test_visualization.py
# Check test_outputs/ for results
```

### 2. Full Examples
```bash
python examples/visualize_policy_example.py
# Creates multiple example visualizations
```

### 3. Custom Visualization
```python
from src.visualize_policy import visualize_sudoku_policy_heatmap

# Your data
policy_probs = ...  # (B, 81) for 9x9 Sudoku
given_mask = ...    # (B, 81) boolean
gt_digits = ...     # (B, 9, 9) optional

# Create figure
fig = visualize_sudoku_policy_heatmap(
    policy_probs=policy_probs,
    given_mask=given_mask,
    gt_digits=gt_digits,
    batch_idx=0,
    save_path="my_heatmap.png",
)
```

## Configuration Options

### Adjust Frequency
```python
VISUALIZATION_INTERVAL = 100   # Every 100 steps (frequent)
VISUALIZATION_INTERVAL = 500   # Every 500 steps (moderate, recommended)
VISUALIZATION_INTERVAL = 1000  # Every 1000 steps (sparse)
```

### Change Colormap
```python
viz_fig = visualize_sudoku_policy_heatmap(
    ...,
    cmap="viridis",  # Try: "YlOrRd", "Blues", "plasma", "hot"
)
```

### Visualize Multiple Samples
```python
for batch_idx in [0, 1, 2, 3]:  # First 4 samples
    viz_fig = visualize_sudoku_policy_heatmap(
        policy_probs=policy_probs,
        given_mask=given_mask,
        gt_digits=gt_digits,
        batch_idx=batch_idx,
        save_path=f"sample_{batch_idx}.png",
    )
    plt.close(viz_fig)
```

## File Locations

- **Visualization code**: `src/visualize_policy.py`
- **Integration helpers**: `src/policy_visualization_hook.py`
- **Examples**: `examples/visualize_policy_example.py`
- **Test outputs**: `test_outputs/`
- **Training outputs**: `outputs/policy_viz/` (create with `mkdir -p outputs/policy_viz`)
- **Detailed guide**: `VISUALIZATION_INTEGRATION.md`

## Next Steps

1. ✓ **Tests passed** - Visualization is working
2. **Integrate into training** - Follow the quick integration above
3. **Run training** - See visualizations in `outputs/policy_viz/` and WandB
4. **Analyze results** - Look for ordering patterns as training progresses

## Troubleshooting

**Problem**: Import error
**Solution**: Run from project root: `cd /home/erbachj/scratch2/projects/kosmos`

**Problem**: No gt_digits
**Solution**: Visualization still works, just won't show digit labels

**Problem**: Slow training
**Solution**: Increase `VISUALIZATION_INTERVAL` or disable temporarily

**Problem**: Out of memory
**Solution**: Always `plt.close(viz_fig)` after logging

## Example Analysis

After training, compare heatmaps across steps:
- **Step 0**: Random/uniform probabilities
- **Step 1000**: Starting to show preferences
- **Step 5000**: Clear ordering patterns emerge
- **Step 10000**: Converged to consistent ordering strategy

Look for patterns like:
- Does policy prefer edges? corners? center?
- Does it generate patches near existing givens?
- Does ordering change based on given configuration?

---

**Ready to use!** Add the code snippet above to your training loop and you're set.

For more details, see `VISUALIZATION_INTEGRATION.md`.
