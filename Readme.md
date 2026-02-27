# Kosmos

## Dataset Preparations

### MNIST

## Training Entrypoints

| Task | Primary script | Notes |
|---|---|---|
| VAE training | `python train_vae.py ...` | Uses `GeneratorTrainer` with VAE-focused presets (for example `config/train_vae.yaml`). |
| Generator pretraining (non-MAR) | `python train_generator.py ...` | Uses internal Hydra pipeline and standard generator presets. |
| MAR generator pretraining | `python train_mar_generator.py ...` | Primary route for MAR in this repo (supports `mar_native`, `flowmatch`, `diffloss`). |
| Policy training | `python train_policy.py ...` | Policy training remains in the internal pipeline. |

### MAR Path Decision

- Use internal Hydra MAR training (`train_mar_generator.py`) for flow-head experiments and policy-compatible training/checkpoints.
- Keep `external/mar/main_mar.py` as optional baseline/reproduction path for official MAR DiffLoss training/eval.
- `pretrain_generator.py` is kept as a backward-compatible alias (prefer the new entrypoints above).
