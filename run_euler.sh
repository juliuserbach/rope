#!/bin/bash

#SBATCH --job-name=kosmos          # Job name
#SBATCH --output=euler_out/kosmos%j.out     # Standard output and error log (%j expands to jobID)
#
#SBATCH --nodes=1                      # Number of nodes (usually 1 if all GPUs are on a single node)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32            # CPU cores per task (adjust as needed)
#
#SBATCH --gpus=rtx_4090:8
#SBATCH --gres=gpumem:24G               # Request 8 GPUs
#SBATCH --mem-per-cpu=4G               # Memory pool for all cores (adjust to your needs)
#SBATCH --tmp=100G                        # Size of local /tmp storage, if supported
#
#SBATCH --time=24:00:00                 # Time limit (e.g., 48 hours)

# Print job info
echo "========== Job Information =========="
echo "Start Time : $(date)"
echo "Running on : $(hostname)"
echo "====================================="

module load stack/2024-06 python_cuda/3.11.6
module load eth_proxy
source .venv/bin/activate
# Show visible GPUs for debugging
nvidia-smi || true

# W&B service startup can be slow on busy cluster nodes.
export WANDB__SERVICE_WAIT="${WANDB__SERVICE_WAIT:-300}"
export WANDB_START_METHOD="${WANDB_START_METHOD:-thread}"
export WANDB_DIR="${WANDB_DIR:-${TMPDIR:-/tmp}/wandb_${SLURM_JOB_ID:-$$}}"
mkdir -p "${WANDB_DIR}"

# Distributed debugging defaults (override via environment if needed).
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-1}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-20000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export TORCH_NCCL_DESYNC_DEBUG="${TORCH_NCCL_DESYNC_DEBUG:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
echo "Distributed debug env:"
echo "  TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG}"
echo "  TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE}"
echo "  TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT}"
echo "  TORCH_NCCL_DESYNC_DEBUG=${TORCH_NCCL_DESYNC_DEBUG}"
echo "  TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING}"
echo "  NCCL_DEBUG=${NCCL_DEBUG}"

########################################
# Parse script-only flags
########################################
COPY_DATA=false
POSITIONAL_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --copy-data)
            COPY_DATA=true
            shift
            ;;
        --)  # end of script-specific options
            shift
            while [[ $# -gt 0 ]]; do
                POSITIONAL_ARGS+=("$1")
                shift
            done
            break
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift
            ;;
    esac
done

# Restore positional args to only what should go to Python
set -- "${POSITIONAL_ARGS[@]}"

########################################
# Optional dataset copy
########################################
if [ "$COPY_DATA" = true ]; then
    echo "Copying FFHQ real images to local scratch for FID warmup: $(date)"
    mkdir -p /scratch/FFHQ
    tar -cf - -C /cluster/work/igp_psr/erbachj/projects/kosmos/data/FFHQ images256x256 | tar -xpf - -C /scratch/FFHQ
    export FFHQ_IMAGE_ROOT="/scratch/FFHQ/images256x256"
    echo "FFHQ_IMAGE_ROOT set to: ${FFHQ_IMAGE_ROOT}"
    echo "Image copy complete: $(date)"
else
    echo "Skipping dataset copy."
fi

########################################
# Determine number of GPUs
########################################
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra _DEV <<< "${CUDA_VISIBLE_DEVICES}"
    AVAILABLE_GPUS=${#_DEV[@]}
else
    AVAILABLE_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]')
    if [[ -z "${AVAILABLE_GPUS}" || "${AVAILABLE_GPUS}" -eq 0 ]]; then
        echo "Warning: could not detect any GPUs (CUDA_VISIBLE_DEVICES unset and nvidia-smi returned 0)."
    fi
fi

if [[ -n "${TORCH_NPROC:-}" ]]; then
    REQUESTED_NPROC=${TORCH_NPROC}
else
    REQUESTED_NPROC=""
fi

if [[ -n "${REQUESTED_NPROC}" ]]; then
    if [[ "${REQUESTED_NPROC}" -ne "${AVAILABLE_GPUS}" ]]; then
        echo "Warning: requested nproc_per_node=${REQUESTED_NPROC} differs from allocated GPUs=${AVAILABLE_GPUS}."
        echo "Using nproc_per_node=${AVAILABLE_GPUS} to match actual GPU allocation."
    fi
fi

if [[ -n "${AVAILABLE_GPUS}" && "${AVAILABLE_GPUS}" -ge 1 ]]; then
    NPROC=${AVAILABLE_GPUS}
else
    echo "No GPUs detected, falling back to NPROC=1."
    NPROC=1
fi

DEFAULT_CONFIG_NAME="${DEFAULT_CONFIG_NAME:-ffhq_island16_pretrain}"
HAS_CONFIG_NAME=false
for arg in "$@"; do
    case "$arg" in
        --config-name|--config-name=*|-cn|-cn=*)
            HAS_CONFIG_NAME=true
            break
            ;;
    esac
done
if [ "${HAS_CONFIG_NAME}" = false ]; then
    set -- --config-name "${DEFAULT_CONFIG_NAME}" "$@"
    echo "No Hydra config name provided; defaulting to --config-name ${DEFAULT_CONFIG_NAME}"
fi

HAS_HYDRA_RUN_DIR=false
for arg in "$@"; do
    case "$arg" in
        hydra.run.dir=*|hydra.run.dir)
            HAS_HYDRA_RUN_DIR=true
            break
            ;;
    esac
done
if [ "${HAS_HYDRA_RUN_DIR}" = false ]; then
    HYDRA_RUN_DIR_OVERRIDE="hydra.run.dir=outputs/\${now:%Y-%m-%d}/\${now:%H-%M-%S}_${SLURM_JOB_ID:-$$}"
    set -- "$@" "${HYDRA_RUN_DIR_OVERRIDE}"
    echo "No hydra.run.dir override provided; defaulting to ${HYDRA_RUN_DIR_OVERRIDE}"
fi

if [[ "${NPROC}" -eq 1 ]]; then
    echo "Launching single-process run with python (available GPUs: ${AVAILABLE_GPUS})"
    python pretrain_generator.py "$@"
else
    echo "Launching torchrun with --nproc_per_node=${NPROC} (available GPUs: ${AVAILABLE_GPUS})"
    torchrun --standalone --nproc_per_node="${NPROC}" --nnodes=1 pretrain_generator.py "$@"
fi
