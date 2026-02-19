#!/bin/bash
#SBATCH --job-name=policy_ffhq
#SBATCH --output=euler_out/policy_ffhq_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=rtx_4090:4
#SBATCH --gres=gpumem:24G
#SBATCH --mem-per-cpu=4G
#SBATCH --tmp=8G
#SBATCH --time=23:59:00

set -euo pipefail

echo "========== Job Information =========="
echo "Start Time : $(date)"
echo "Running on : $(hostname)"
echo "====================================="

module load stack/2024-06 python_cuda/3.11.6
module load eth_proxy
source .venv/bin/activate

nvidia-smi || true

# Optional: make sure the dependency is available if the venv was created earlier.
pip install --quiet --disable-pip-version-check ema-pytorch

# Give W&B service more time to start on busy nodes.
export WANDB__SERVICE_WAIT=120

# Optional: set W&B run name via --export or inline sbatch env.
WANDB_NAME="${WANDB_NAME:-}"

# Checkpoint path must be provided via --export or inline sbatch env.
GENERATOR_CKPT="${GENERATOR_CKPT:-}"
if [[ -z "${GENERATOR_CKPT}" ]]; then
  echo "ERROR: Set GENERATOR_CKPT to the pretrained generator checkpoint path."
  echo "Example: sbatch --export=GENERATOR_CKPT=/path/to/checkpoint.pt run_policy_ffhq.sbatch"
  exit 1
fi

# Derive number of GPUs allocated (fallback to 1).
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _DEV <<< "${CUDA_VISIBLE_DEVICES}"
  NPROC=${#_DEV[@]}
else
  NPROC=1
fi

echo "Launching torchrun with --nproc_per_node=${NPROC}"

torchrun --standalone --nproc_per_node="${NPROC}" --nnodes=1 \
  train_policy.py \
  --config-name policy_train \
  model=ffhq256_d1_d12 \
  data=ffhq256_wds \
  env.prefill=none \
  generator_checkpoint="${GENERATOR_CKPT}" \
  ${WANDB_NAME:+logging.name="${WANDB_NAME}"} \
  "$@"
