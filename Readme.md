# Kosmos

Kosmos is a Hydra-based research codebase for:
- autoregressive/diffusion-style generator pretraining,
- VAE pretraining,
- GRPO policy training over patch-order decisions,
- Sudoku and image-generation experiments (MNIST Sudoku, FFHQ, ImageNet latents).

The main training stack lives under `src/training/*` and is exposed by small entrypoint scripts in the repo root.

## Repository layout

- `train_generator.py`: generator pretraining (non-MAR default path)
- `train_mar_generator.py`: MAR-style generator pretraining (flow/diffloss heads)
- `train_vae.py`: VAE-focused training preset
- `train_policy.py`: policy training with `Environment` + GRPO
- `config/`: Hydra config groups and experiment presets
- `src/`: models, environment, losses, trainer implementations
- `data/`: dataset loaders and (optionally) local dataset roots
- `scripts/`: data conversion/caching utilities (FFHQ/ImageNet WebDataset)
- `external/`: upstream submodules (`DiT`, `mar`, `rotary_embedding_torch`)

## Setup

1. Clone and initialize submodules:

```bash
git submodule update --init --recursive
```

2. Create/activate a virtualenv (or use your existing one):

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Hydra basics

All entrypoints are Hydra apps. You can:
- pick a top-level preset: `--config-name <name>`
- override any field inline: `trainer.batch_size=64`
- swap config groups: `model=ffhq256_d1_d12 data=ffhq256_wds`

Refactor note:
- evaluation scheduling now lives under `trainer.evaluation.*`
- logging/diagnostics/qualitative hooks now live under `trainer.observability.*`
- optional heavy features are enabled via `trainer.observability.hooks=[...]`

Useful discovery commands:

```bash
.venv/bin/python train_generator.py --help
.venv/bin/python train_policy.py --help
```

## Data configuration

Common dataset roots/patterns are configured via env vars in `config/data/*.yaml`.

- MNIST: auto-downloaded by torchvision (`MNIST_ROOT`, default `data/MNIST`)
- MNIST Sudoku: `SUDOKU_ROOT` (default `data/sudoku_data/datasets/mnist_sudoku`)
- FFHQ latents WebDataset: `FFHQ_WDS_PATTERN`
- FFHQ images WebDataset: `FFHQ_IMAGE_WDS_PATTERN`
- FFHQ real image root for FID: `FFHQ_IMAGE_ROOT`
- ImageNet KL16 WebDataset: `IMAGENET_TRAIN_KL16_WDS_PATTERN` and `IMAGENET_VAL_KL16_WDS_PATTERN`

Data prep helpers:
- `scripts/convert_to_webdataset.py` (FFHQ latents -> WDS)
- `scripts/convert_ffhq_images_to_webdataset.py` (FFHQ images -> WDS)
- `scripts/cache_imagenet_kl16_to_wds.py` (ImageNet images -> KL16 WDS)

## Training quickstart

### 1) Generator pretraining

Default (MNIST-style baseline):

```bash
.venv/bin/python train_generator.py
```

Sudoku generator preset:

```bash
.venv/bin/python train_generator.py --config-name sudoku_generator
```

FFHQ island16 pretraining preset:

```bash
.venv/bin/python train_generator.py --config-name ffhq_island16_pretrain
```

### 2) MAR generator pretraining

`train_mar_generator.py` defaults to `config/imagenet_mar_flow_pretrain.yaml`:

```bash
.venv/bin/python train_mar_generator.py
```

### 3) VAE pretraining

```bash
.venv/bin/python train_vae.py
```

### 4) Policy training (GRPO)

Sudoku policy:

```bash
.venv/bin/python train_policy.py --config-name policy_sudoku
```

FFHQ policy (requires a pretrained generator checkpoint):

```bash
.venv/bin/python train_policy.py --config-name policy_train generator_checkpoint=/abs/path/to/checkpoint.pt
```

ImageNet MAR policy preset:

```bash
.venv/bin/python train_policy.py --config-name policy_imagenet_mar_bidir
```

### 5) Multi-GPU launch

Use `torchrun` for DDP:

```bash
torchrun --standalone --nproc_per_node=4 train_policy.py --config-name policy_sudoku
```

Cluster examples are included in:
- `run_euler.sh`
- `run_policy.sh`
- `run_policy_sudoku.sbatch`
- `run_policy_ffhq.sbatch`

## Evaluation

Evaluation is integrated into training (`trainer.eval_interval`, `trainer.eval_metrics`).

For policy-only evaluation without updates:

```bash
.venv/bin/python train_policy.py --config-name policy_sudoku trainer.eval_only=true
```

## Outputs and checkpoints

By default, Hydra writes runs to `outputs/<date>/<time>/`.

Typical artifacts:
- `.hydra/` (resolved config)
- `checkpoints/checkpoint_step_*.pt`
- `checkpoints/checkpoint_best.pt` (if enabled)
- `checkpoints/checkpoint_final.pt`
- `qualitative/` rollout GIFs and grids (policy runs)

## Environment module docs

Yes, a separate env doc makes sense. See:
- `src/ENVIRONMENT.md`

It explains:
- `Environment.reset(...)` and `step(...)`,
- prefill/conditioning behavior,
- reward configuration (`log_prob_reward`, divergence settings, etc.),
- `config/env/{base,sudoku_reward,teacher_forced}.yaml`.

## Related docs

- `QUICKSTART_VISUALIZATION.md`
- `VISUALIZATION_INTEGRATION.md`
- `external/mar/README.md`
