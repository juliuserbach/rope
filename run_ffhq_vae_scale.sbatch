#!/bin/bash
#SBATCH --job-name=ffhq_vae_scale
#SBATCH --output=euler_out/ffhq_vae_scale_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=rtx_4090:1
#SBATCH --gres=gpumem:24G
#SBATCH --mem-per-cpu=4G
#SBATCH --tmp=8G
#SBATCH --time=08:00:00

set -euo pipefail

echo "========== Job Information =========="
echo "Start Time : $(date)"
echo "Running on : $(hostname)"
echo "====================================="

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

module load stack/2024-06 python_cuda/3.11.6
module load eth_proxy

if [[ ! -f ".venv/bin/activate" ]]; then
  echo "ERROR: .venv/bin/activate not found in ${PROJECT_ROOT}"
  echo "Submit with: cd /cluster/work/igp_psr/erbachj/projects/kosmos && sbatch run_ffhq_vae_scale.sbatch"
  exit 1
fi

source .venv/bin/activate
export PYTHONUNBUFFERED=1

# Required
CHECKPOINT="${CHECKPOINT:-}"
if [[ -z "${CHECKPOINT}" ]]; then
  echo "ERROR: Set CHECKPOINT to the VAE checkpoint path."
  echo "Example: sbatch --export=CHECKPOINT=outputs/vae_pretraining/.../checkpoint_step_340000.pt run_ffhq_vae_scale.sbatch"
  exit 1
fi

# Optional overrides
OUTPUT="${OUTPUT:-}"
IN_PLACE="${IN_PLACE:-0}"           # 1 -> overwrite CHECKPOINT
DATA_CONFIG="${DATA_CONFIG:-config/data/ffhq256_images_wds.yaml}"
SHARD_PATTERN="${SHARD_PATTERN:-}"
IMAGE_RESOLUTION="${IMAGE_RESOLUTION:-}"
EPOCH_LENGTH="${EPOCH_LENGTH:-}"
SHUFFLE_BUFFER="${SHUFFLE_BUFFER:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
MAX_SAMPLES="${MAX_SAMPLES:-70000}"
USE_MODE="${USE_MODE:-0}"           # 1 -> posterior mode, 0 -> sample
DEVICE="${DEVICE:-cuda}"
VAE_CONFIG="${VAE_CONFIG:-}"
LOAD_STRICT="${LOAD_STRICT:-0}"     # 1 -> strict state_dict loading

CMD=(
  .venv/bin/python
  -u
  scripts/compute_vae_scale_from_ffhq.py
  --checkpoint "${CHECKPOINT}"
  --data-config "${DATA_CONFIG}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --max-samples "${MAX_SAMPLES}"
  --shuffle-buffer "${SHUFFLE_BUFFER}"
  --device "${DEVICE}"
)

if [[ -n "${OUTPUT}" ]]; then
  CMD+=(--output "${OUTPUT}")
fi
if [[ "${IN_PLACE}" == "1" ]]; then
  CMD+=(--in-place)
fi
if [[ "${USE_MODE}" == "1" ]]; then
  CMD+=(--use-mode)
fi
if [[ -n "${SHARD_PATTERN}" ]]; then
  CMD+=(--shard-pattern "${SHARD_PATTERN}")
fi
if [[ -n "${IMAGE_RESOLUTION}" ]]; then
  CMD+=(--image-resolution "${IMAGE_RESOLUTION}")
fi
if [[ -n "${EPOCH_LENGTH}" ]]; then
  CMD+=(--epoch-length "${EPOCH_LENGTH}")
fi
if [[ -n "${VAE_CONFIG}" ]]; then
  CMD+=(--vae-config "${VAE_CONFIG}")
fi
if [[ "${LOAD_STRICT}" == "1" ]]; then
  CMD+=(--load-strict)
fi

# Pass through any extra CLI args given after the sbatch script name.
CMD+=("$@")

echo "Scale job config:"
echo "  CHECKPOINT=${CHECKPOINT}"
echo "  OUTPUT=${OUTPUT:-<auto:_scaled.pt>}"
echo "  IN_PLACE=${IN_PLACE}"
echo "  DATA_CONFIG=${DATA_CONFIG}"
echo "  SHARD_PATTERN=${SHARD_PATTERN:-<default-from-config>}"
echo "  IMAGE_RESOLUTION=${IMAGE_RESOLUTION:-<default-from-config>}"
echo "  EPOCH_LENGTH=${EPOCH_LENGTH:-<default-from-config>}"
echo "  BATCH_SIZE=${BATCH_SIZE}"
echo "  NUM_WORKERS=${NUM_WORKERS}"
echo "  MAX_SAMPLES=${MAX_SAMPLES}"
echo "  SHUFFLE_BUFFER=${SHUFFLE_BUFFER}"
echo "  DEVICE=${DEVICE}"
echo "  USE_MODE=${USE_MODE}"

echo "Running: ${CMD[*]}"
"${CMD[@]}"

echo "Finished at: $(date)"
