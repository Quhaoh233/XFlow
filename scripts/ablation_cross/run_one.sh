#!/usr/bin/env bash
# Train one cross-setting ablation experiment and automatically evaluate its best
# checkpoint with Euler-30 and Heun-30 (default: w=1.0).
#
# Usage:
#   bash scripts/ablation_cross/run_one.sh <exp_id>
#
# Environment overrides:
#   GPU=0                  Pin to a specific GPU via CUDA_VISIBLE_DEVICES
#   OUTPUT_ROOT=...        Base output directory (default: outputs/ablation_cross)
#   PYTHON_BIN=python      Python executable to use
#   GUIDANCE_SCALES="1.0"  Space-separated CFG guidance scales (default: "1.0")
#   SMOKE=1                Fast 1-epoch smoke verification
#   SKIP_DONE=1            Skip if eval_results.json already exists
#   EXTRA_TRAIN_ARGS="..." Extra CLI args forwarded to train.py

set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash $0 <exp_id>" >&2
    exit 1
fi

EXP_NAME="$(resolve_exp_name "$1")"
CONFIG_PATH="$(exp_config_path "${EXP_NAME}")"
OUT_DIR="${OUTPUT_ROOT}/${EXP_NAME}"
mkdir -p "${OUT_DIR}"

if [[ "${SKIP_DONE:-0}" == "1" && -f "${OUT_DIR}/eval_results.json" ]]; then
    echo "[$(date)] SKIP ${EXP_NAME}: ${OUT_DIR}/eval_results.json already exists."
    exit 0
fi

if [[ -n "${GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU}"
fi

RUN_LOG="${OUT_DIR}/run.log"
cd "${REPO_ROOT}"

TRAIN_CMD=(
    "${PYTHON_BIN}" -u train.py
    --config "${CONFIG_PATH}"
    --output_dir "${OUT_DIR}"
)

if [[ "${SMOKE:-0}" == "1" ]]; then
    TRAIN_CMD+=(
        --epochs 1
        --steps_per_epoch 10
        --fid_num_samples_train 100
        --sample_steps 5
        --log_every 5
    )
fi

if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_TRAIN_ARGS})
    TRAIN_CMD+=("${EXTRA_ARR[@]}")
fi

{
    echo "=================================================================="
    echo "[$(date)] START ${EXP_NAME}"
    echo "  config=${CONFIG_PATH}"
    echo "  output_dir=${OUT_DIR}"
    echo "  python=${PYTHON_BIN}"
    echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<default>}"
    echo "  OMP_NUM_THREADS=${OMP_NUM_THREADS} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}"
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "  GPU(s): $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tr '\n' '; ')"
    fi
    echo "=================================================================="

    "${TRAIN_CMD[@]}"

    echo "[$(date)] Training finished for ${EXP_NAME}; starting test-set evaluation..."
    OUTPUT_ROOT="${OUTPUT_ROOT}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    GUIDANCE_SCALES="${GUIDANCE_SCALES}" \
    SOLVERS="${SOLVERS}" \
    SAMPLE_STEPS="${SAMPLE_STEPS}" \
    FID_NUM_SAMPLES="${FID_NUM_SAMPLES}" \
    SMOKE="${SMOKE:-0}" \
    bash "${SCRIPT_DIR}/eval_one.sh" "${EXP_NAME}"

    echo "[$(date)] FINISHED ${EXP_NAME}"
} 2>&1 | tee -a "${RUN_LOG}"
