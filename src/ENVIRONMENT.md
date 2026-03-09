# Environment module (`src/env.py`)

This document explains the RL environment used by policy training in Kosmos.

## Purpose

`Environment` wraps a generator model plus a dataset stream into an episode-style interface:
- `reset(...)` prepares a partially-filled state (for example Sudoku givens),
- `step(...)` applies patch actions, runs generation/reward logic, and updates rollout state.

It is used primarily by `train_policy.py` through `src/training/policy_trainer.py`.

## Core API

### `reset(given_ratio, group_size=1)`

Builds an initial state dictionary from the next dataloader batch.

Important behavior:
- Supports scalar or per-sample `given_ratio` in `[0, 1]`.
- Optionally replicates each base sample `group_size` times (for GRPO grouping).
- Applies Sudoku prefill when `env.prefill=sudoku`.
- Optionally VAE-encodes inputs when `trainer.online_encoding=true`.
- Initializes generator KV cache and reward bookkeeping tensors.

Returned state includes (non-exhaustive):
- `mask`: remaining action mask (which patch indices are still available),
- `history`, `history_latent`, `history_idx`, `history_mask`,
- `gt`, `gt_patches`, `condition`, `given_mask`,
- `kv_cache`, `done_mask`, `valid`,
- `accumulated_log_probs`, `log_prob_per_patch`.

### `step(state, action, t, fast_rollout=False, timing=None)`

Advances one environment step with selected patch index/indices.

Important behavior:
- Updates masks/history and handles revisit logic.
- Can run in `fast_rollout=True` teacher-forced mode (skips expensive reward path).
- Maintains and rewinds/resets KV caches when needed.
- Computes reward terms from `env.reward.*` config.
- Returns next state, reward, done flags, and diagnostics.

## Config: `config/env/*.yaml`

Environment config is selected by Hydra group `env=...`.

Main presets:
- `env=base`: default log-prob reward path (Sudoku-oriented defaults).
- `env=sudoku_reward`: outcome-focused Sudoku reward variant.
- `env=teacher_forced`: teacher-forcing style reward target defaults.

### Key fields

- `prefill`: `sudoku` or `none`
- `given_ratio`: null, scalar, range, or discrete list (sampled by trainer)
- `given_ratio_sampling`: `per_update` or `per_group`
- `condition_mode`: `labels`, `givens_tokens`, or `none`
- `terminate_on_invalid`: end trajectories after invalid move states
- `teacher_forcing`: toggles teacher-forced behavior in policy workflows
- `givens.mode`: `random` or `fixed`
- `givens.history_order`: `random` or `sorted`

### Reward block (`env.reward`)

Common controls:
- `log_prob_reward` and `log_prob_reward_scale`
- `log_prob_reward_mode` (currently `per_step` only)
- `log_prob_reward_target`: `sample` or `ground_truth`
- `log_prob_reward_precision`: `fp32` or `match`
- `log_prob_reward_compile`: compile log-prob path
- `divergence_method`: `exact` or `hutchinson`
- `hutchinson_samples`, `hutchinson_noise_type`
- Sudoku validity/accuracy knobs include:
- `validity_mode`: `solvable` or `local`
- `accuracy`, `digit_accuracy`
- `positive_accuracy_reward`, `positive_digit_accuracy_reward`
- `negative_accuracy_penalty`
- `solution_set`, `solution_set_max`

## Common override examples

Run policy with fixed givens ratio:

```bash
.venv/bin/python train_policy.py --config-name policy_sudoku env.given_ratio=0.4
```

Sample givens ratio per GRPO group:

```bash
.venv/bin/python train_policy.py --config-name policy_sudoku env.given_ratio=[0.2,0.8] env.given_ratio_sampling=per_group
```

Switch divergence estimator:

```bash
.venv/bin/python train_policy.py --config-name policy_sudoku env.reward.divergence_method=hutchinson env.reward.hutchinson_samples=8
```

## Where it is wired in

- Environment construction and usage: `src/training/policy_trainer.py`
- Metric/eval rollout usage: `src/evaluation/policy_eval.py`
- Base env configs: `config/env/base.yaml`, `config/env/sudoku_reward.yaml`, `config/env/teacher_forced.yaml`
