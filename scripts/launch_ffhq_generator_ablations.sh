#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUN_SCRIPT_DEFAULT="${PROJECT_ROOT}/run_euler.sh"
CONFIG_NAME="ffhq_ablate"
RUN_SCRIPT="${RUN_SCRIPT_DEFAULT}"
STAGE="a"
SEED=42
DRY_RUN=false
EXTRA_OVERRIDES=()

# Baseline optimization for all non-optimization stages.
BASE_LR="${BASE_LR:-0.0002}"
BASE_EMA="${BASE_EMA:-0.999}"
RUN_PREFIX="${RUN_PREFIX:-ffhq_gen_ablate}"

usage() {
  cat <<'EOF'
Launch FFHQ generator ablations through run_euler.sh + Hydra overrides.

Usage:
  scripts/launch_ffhq_generator_ablations.sh [options] [extra hydra overrides...]

Options:
  --stage <a|b|c|d|all>   Which ablation stage to launch (default: a)
  --seed <int>            run.seed override (default: 42)
  --config-name <name>    Hydra config name (default: ffhq_ablate)
  --run-script <path>     Path to SLURM wrapper (default: ./run_euler.sh)
  --dry-run               Print sbatch commands but do not submit
  -h, --help              Show this help

Environment variables:
  BASE_LR, BASE_EMA       Baseline optimization overrides
  RUN_PREFIX              Prefix for logging.name
  DEPTH_SWEEP_STEPS       Stage B fixed diffusion steps (default: 15)
  DEPTH_BASE_MODEL        Stage B base model (default: ffhq256_d12)
  CAPACITY_BASE_MODEL     Stage C base model (default: ffhq256_d12)
  CAPACITY_HISTORY_DEPTH  Stage C fixed history depth (default: 6)
  CAPACITY_STEPS          Stage C fixed diffusion steps (default: 15)
  OPT_BASE_MODEL          Stage D base model (default: ffhq256_d12)
  OPT_HISTORY_DEPTH       Stage D fixed history depth (default: 6)
  OPT_STEPS               Stage D fixed diffusion steps (default: 15)
  OPT_DIFF_DEPTH          Stage D fixed diffusion MLP depth (default: 3)
  OPT_DIFF_WIDTH          Stage D fixed diffusion MLP width (default: 1024)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="${2:-}"
      shift 2
      ;;
    --seed)
      SEED="${2:-}"
      shift 2
      ;;
    --config-name)
      CONFIG_NAME="${2:-}"
      shift 2
      ;;
    --run-script)
      RUN_SCRIPT="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_OVERRIDES+=("$@")
      break
      ;;
    *)
      EXTRA_OVERRIDES+=("$1")
      shift
      ;;
  esac
done

if [[ ! -f "${RUN_SCRIPT}" ]]; then
  echo "Run script not found: ${RUN_SCRIPT}" >&2
  exit 1
fi

submit_run() {
  local run_name="$1"
  shift
  local cmd=(
    sbatch "${RUN_SCRIPT}"
    --config-name "${CONFIG_NAME}"
    "run.seed=${SEED}"
    "logging.name=${run_name}"
    "optim.lr=${BASE_LR}"
    "trainer.ema_decay=${BASE_EMA}"
  )
  cmd+=("$@")
  if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
    cmd+=("${EXTRA_OVERRIDES[@]}")
  fi

  echo
  echo "==> ${run_name}"
  printf '    %q ' "${cmd[@]}"
  echo

  if [[ "${DRY_RUN}" == "true" ]]; then
    return
  fi
  "${cmd[@]}"
}

submit_run_with_opt() {
  local run_name="$1"
  local opt_lr="$2"
  local opt_ema="$3"
  shift 3
  local cmd=(
    sbatch "${RUN_SCRIPT}"
    --config-name "${CONFIG_NAME}"
    "run.seed=${SEED}"
    "logging.name=${run_name}"
    "optim.lr=${opt_lr}"
    "trainer.ema_decay=${opt_ema}"
  )
  cmd+=("$@")
  if [[ ${#EXTRA_OVERRIDES[@]} -gt 0 ]]; then
    cmd+=("${EXTRA_OVERRIDES[@]}")
  fi

  echo
  echo "==> ${run_name}"
  printf '    %q ' "${cmd[@]}"
  echo

  if [[ "${DRY_RUN}" == "true" ]]; then
    return
  fi
  "${cmd[@]}"
}

run_stage_a() {
  # Deconfound history-depth vs diffusion-step count.
  submit_run "${RUN_PREFIX}_A1_d1_s10" "model=ffhq256_d1_d12"
  submit_run "${RUN_PREFIX}_A2_d6_s10" "model=ffhq256_d12_s10"
  submit_run "${RUN_PREFIX}_A3_d1_s15" "model=ffhq256_d1_d12_s15"
  submit_run "${RUN_PREFIX}_A4_d6_s15" "model=ffhq256_d12"
}

run_stage_b() {
  # Sweep history encoder depth at fixed diffusion steps.
  local depth_base_model="${DEPTH_BASE_MODEL:-ffhq256_d12}"
  local depth_steps="${DEPTH_SWEEP_STEPS:-15}"
  submit_run "${RUN_PREFIX}_B1_hist1_s${depth_steps}" \
    "model=${depth_base_model}" \
    "model.generator.history_encoder.depth=1" \
    "model.generator.num_diffusion_steps=${depth_steps}"
  submit_run "${RUN_PREFIX}_B2_hist3_s${depth_steps}" \
    "model=${depth_base_model}" \
    "model.generator.history_encoder.depth=3" \
    "model.generator.num_diffusion_steps=${depth_steps}"
  submit_run "${RUN_PREFIX}_B3_hist6_s${depth_steps}" \
    "model=${depth_base_model}" \
    "model.generator.history_encoder.depth=6" \
    "model.generator.num_diffusion_steps=${depth_steps}"
}

run_stage_c() {
  # Sweep diffusion head capacity at fixed architecture context.
  local cap_model="${CAPACITY_BASE_MODEL:-ffhq256_d12}"
  local cap_hist_depth="${CAPACITY_HISTORY_DEPTH:-6}"
  local cap_steps="${CAPACITY_STEPS:-15}"
  submit_run "${RUN_PREFIX}_C1_fd3_fw1024" \
    "model=${cap_model}" \
    "model.generator.history_encoder.depth=${cap_hist_depth}" \
    "model.generator.num_diffusion_steps=${cap_steps}" \
    "model.generator.diffusion_depth=3" \
    "model.generator.diffusion_width=1024"
  submit_run "${RUN_PREFIX}_C2_fd6_fw1024" \
    "model=${cap_model}" \
    "model.generator.history_encoder.depth=${cap_hist_depth}" \
    "model.generator.num_diffusion_steps=${cap_steps}" \
    "model.generator.diffusion_depth=6" \
    "model.generator.diffusion_width=1024"
  submit_run "${RUN_PREFIX}_C3_fd3_fw1536" \
    "model=${cap_model}" \
    "model.generator.history_encoder.depth=${cap_hist_depth}" \
    "model.generator.num_diffusion_steps=${cap_steps}" \
    "model.generator.diffusion_depth=3" \
    "model.generator.diffusion_width=1536"
  submit_run "${RUN_PREFIX}_C4_fd6_fw1536" \
    "model=${cap_model}" \
    "model.generator.history_encoder.depth=${cap_hist_depth}" \
    "model.generator.num_diffusion_steps=${cap_steps}" \
    "model.generator.diffusion_depth=6" \
    "model.generator.diffusion_width=1536"
}

run_stage_d() {
  # Optimization sweep on a fixed architecture.
  local opt_model="${OPT_BASE_MODEL:-ffhq256_d12}"
  local opt_hist_depth="${OPT_HISTORY_DEPTH:-6}"
  local opt_steps="${OPT_STEPS:-15}"
  local opt_diff_depth="${OPT_DIFF_DEPTH:-3}"
  local opt_diff_width="${OPT_DIFF_WIDTH:-1024}"
  submit_run_with_opt "${RUN_PREFIX}_D1_lr5e-4_ema0p99" 0.0005 0.99 \
    "model=${opt_model}" \
    "model.generator.history_encoder.depth=${opt_hist_depth}" \
    "model.generator.num_diffusion_steps=${opt_steps}" \
    "model.generator.diffusion_depth=${opt_diff_depth}" \
    "model.generator.diffusion_width=${opt_diff_width}"
  submit_run_with_opt "${RUN_PREFIX}_D2_lr2e-4_ema0p999" 0.0002 0.999 \
    "model=${opt_model}" \
    "model.generator.history_encoder.depth=${opt_hist_depth}" \
    "model.generator.num_diffusion_steps=${opt_steps}" \
    "model.generator.diffusion_depth=${opt_diff_depth}" \
    "model.generator.diffusion_width=${opt_diff_width}"
  submit_run_with_opt "${RUN_PREFIX}_D3_lr1e-4_ema0p9999" 0.0001 0.9999 \
    "model=${opt_model}" \
    "model.generator.history_encoder.depth=${opt_hist_depth}" \
    "model.generator.num_diffusion_steps=${opt_steps}" \
    "model.generator.diffusion_depth=${opt_diff_depth}" \
    "model.generator.diffusion_width=${opt_diff_width}"
}

case "${STAGE}" in
  a|A)
    run_stage_a
    ;;
  b|B)
    run_stage_b
    ;;
  c|C)
    run_stage_c
    ;;
  d|D)
    run_stage_d
    ;;
  all|ALL)
    run_stage_a
    run_stage_b
    run_stage_c
    run_stage_d
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    usage
    exit 1
    ;;
esac

echo
echo "Done. Stage '${STAGE}' submissions complete."
