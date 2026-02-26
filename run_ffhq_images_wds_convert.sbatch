#!/bin/bash
#SBATCH --job-name=ffhq_wds_convert
#SBATCH --output=euler_out/ffhq_wds_convert_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --tmp=16G
#SBATCH --time=12:00:00

set -euo pipefail

echo "========== Job Information =========="
echo "Start Time : $(date)"
echo "Running on : $(hostname)"
echo "====================================="

# In SLURM, the script may run from a temporary spool copy; prefer submit dir.
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_ROOT}"

module load stack/2024-06 python_cuda/3.11.6
module load eth_proxy
if [[ ! -f ".venv/bin/activate" ]]; then
  echo "ERROR: .venv/bin/activate not found in ${PROJECT_ROOT}"
  echo "Submit with: cd /cluster/work/igp_psr/erbachj/projects/kosmos && sbatch run_ffhq_images_wds_convert.sbatch"
  exit 1
fi
source .venv/bin/activate
export PYTHONUNBUFFERED=1

IMAGES_DIR="${IMAGES_DIR:-data/FFHQ/images1024x1024}"
ATTRIBUTES_DIR="${ATTRIBUTES_DIR:-data/FFHQ/json}"
OUTPUT_DIR="${OUTPUT_DIR:-data/FFHQ_images_wds}"
SAMPLES_PER_SHARD="${SAMPLES_PER_SHARD:-1000}"
EXTENSIONS="${EXTENSIONS:-.png,.jpg,.jpeg,.webp}"
FIRST_N="${FIRST_N:-}"
QUIET="${QUIET:-0}"

echo "Conversion config:"
echo "  IMAGES_DIR=${IMAGES_DIR}"
echo "  ATTRIBUTES_DIR=${ATTRIBUTES_DIR}"
echo "  OUTPUT_DIR=${OUTPUT_DIR}"
echo "  SAMPLES_PER_SHARD=${SAMPLES_PER_SHARD}"
echo "  EXTENSIONS=${EXTENSIONS}"
if [[ -n "${FIRST_N}" ]]; then
  echo "  FIRST_N=${FIRST_N}"
fi

CMD=(
  .venv/bin/python
  -u
  scripts/convert_ffhq_images_to_webdataset.py
  --images-dir "${IMAGES_DIR}"
  --attributes-dir "${ATTRIBUTES_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --samples-per-shard "${SAMPLES_PER_SHARD}"
  --extensions "${EXTENSIONS}"
)

if [[ -n "${FIRST_N}" ]]; then
  CMD+=(--first-n "${FIRST_N}")
fi

if [[ "${QUIET}" == "1" ]]; then
  CMD+=(--quiet)
fi

# Pass through any additional CLI args provided to sbatch script.
CMD+=("$@")

echo "Running: ${CMD[*]}"
"${CMD[@]}"

echo "Finished at: $(date)"
