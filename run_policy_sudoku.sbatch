#!/bin/bash
#SBATCH --job-name=policy_sudoku
#SBATCH --output=euler_out/policy_sudoku_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=rtx_4090:8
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

nvidia-smi

# Optional: make sure the dependency is available if the venv was created earlier.
pip install --quiet --disable-pip-version-check ema-pytorch

# Give W&B service more time to start on busy nodes.
export WANDB__SERVICE_WAIT=120

# Optional: set W&B run name via --export or inline sbatch env.
WANDB_NAME="${WANDB_NAME:-}"

# Optional checkpoint override via --export or inline sbatch env.
# If unset, train_policy.py uses the config's `generator_checkpoint`.
GENERATOR_CKPT="${GENERATOR_CKPT:-}"

# Derive number of GPUs allocated (fallback to 1).
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _DEV <<< "${CUDA_VISIBLE_DEVICES}"
  NPROC=${#_DEV[@]}
else
  NPROC=1
fi

echo "Launching torchrun with --nproc_per_node=${NPROC}"

HAS_CONFIG_NAME=0
HAS_LOGGING_NAME=0
for arg in "$@"; do
  if [[ "${arg}" == "--config-name" || "${arg}" == "-cn" || "${arg}" == --config-name=* || "${arg}" == -cn=* ]]; then
    HAS_CONFIG_NAME=1
  fi
  if [[ "${arg}" == logging.name=* ]]; then
    HAS_LOGGING_NAME=1
  fi
done

cmd=(
  torchrun
  --standalone
  --nproc_per_node="${NPROC}"
  --nnodes=1
  train_policy.py
)

if [[ "${HAS_CONFIG_NAME}" -eq 0 ]]; then
  cmd+=(--config-name policy_sudoku)
fi

if [[ -n "${GENERATOR_CKPT}" ]]; then
  cmd+=("generator_checkpoint=${GENERATOR_CKPT}")
fi
if [[ -n "${WANDB_NAME}" && "${HAS_LOGGING_NAME}" -eq 0 ]]; then
  cmd+=("logging.name=${WANDB_NAME}")
fi
cmd+=("$@")

"${cmd[@]}"
