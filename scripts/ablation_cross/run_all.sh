#!/usr/bin/env bash
# Batch runner for the 2x2x2x2 cross-setting ablation experiments with optional
# multi-GPU dynamic scheduling.
#
# Usage:
#   bash scripts/ablation_cross/run_all.sh [OPTIONS] [EXP_IDS...]
#
# Groups (--group):
#   todo          6 remaining experiments: 06 07 08 02 03 05 (new cross-settings first) [default]
#   new           3 brand-new cross-settings: 06 07 08
#   missing_heun  3 rows with Euler-30 in paper but missing Heun-30: 02 03 05
#   all           All 8 rows: 01 02 03 04 05 06 07 08
#
# Options:
#   --group <name>             Preset group (ignored if explicit EXP_IDS are passed)
#   --gpus <list>              Comma-separated GPU IDs, e.g. "0,1,2,3" (runs in parallel)
#   --output-root <dir>        Base output dir (default: outputs/ablation_cross)
#   --guidance-scales "<w...>" Space-separated CFG guidance scales (default: "1.0")
#   --skip-done                Skip experiments that already have eval_results.json
#   --smoke                    Fast 1-epoch smoke verification
#   --dry-run                  Print execution plan without running
#   -h, --help                 Show this help message
#
# Examples:
#   bash scripts/ablation_cross/run_all.sh --group new
#   bash scripts/ablation_cross/run_all.sh --group todo --gpus 0,1,2,3 --skip-done
#   bash scripts/ablation_cross/run_all.sh 06 07 08 --gpus 0,1,2
#   bash scripts/ablation_cross/run_all.sh --smoke 06

set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

GROUP="todo"
GPUS_CSV=""
SKIP_DONE=0
SMOKE=0
DRY_RUN=0
EXPLICIT_IDS=()

show_help() {
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --group)
            GROUP="$2"
            shift 2
            ;;
        --gpus)
            GPUS_CSV="$2"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --guidance-scales)
            GUIDANCE_SCALES="$2"
            shift 2
            ;;
        --skip-done)
            SKIP_DONE=1
            shift
            ;;
        --smoke)
            SMOKE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        -*)
            echo "ERROR: Unknown option '$1'" >&2
            show_help >&2
            exit 1
            ;;
        *)
            EXPLICIT_IDS+=("$1")
            shift
            ;;
    esac
done

RAW_LIST=()
if [[ ${#EXPLICIT_IDS[@]} -gt 0 ]]; then
    RAW_LIST=("${EXPLICIT_IDS[@]}")
else
    case "${GROUP}" in
        todo)
            RAW_LIST=(06 07 08 02 03 05)
            ;;
        new)
            RAW_LIST=(06 07 08)
            ;;
        missing_heun)
            RAW_LIST=(02 03 05)
            ;;
        all)
            RAW_LIST=(01 02 03 04 05 06 07 08)
            ;;
        ot)
            RAW_LIST=(09 10 11 12)
            ;;
        sc)
            RAW_LIST=(13 14)
            ;;
        brownian)
            RAW_LIST=(15)
            ;;
        extended)
            RAW_LIST=(09 10 11 12 13 14 15)
            ;;
        *)
            echo "ERROR: Unknown --group '${GROUP}'. Choose from: todo, new, missing_heun, all, ot, sc, brownian, extended" >&2
            exit 1
            ;;
    esac
fi

TARGETS=()
for id in "${RAW_LIST[@]}"; do
    TARGETS+=("$(resolve_exp_name "${id}")")
done

GPU_LIST=()
if [[ -n "${GPUS_CSV}" ]]; then
    IFS=',' read -r -a GPU_LIST <<< "${GPUS_CSV}"
fi

echo "=================================================================="
echo "XFlow Cross-Setting Ablation Batch Runner"
echo "  Repo root:       ${REPO_ROOT}"
echo "  Output root:     ${OUTPUT_ROOT}"
echo "  Python:          ${PYTHON_BIN}"
echo "  Guidance scales: ${GUIDANCE_SCALES}"
echo "  Smoke mode:      ${SMOKE}"
echo "  Skip done:       ${SKIP_DONE}"
if [[ ${#GPU_LIST[@]} -gt 0 ]]; then
    echo "  GPUs (parallel): ${GPU_LIST[*]}"
else
    echo "  GPUs (serial):   ${CUDA_VISIBLE_DEVICES:-<default>}"
fi
echo "  Experiments (${#TARGETS[@]}):"
for exp in "${TARGETS[@]}"; do
    echo "    - ${exp}  ($(exp_config_path "${exp}"))"
done
echo "=================================================================="

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] No commands executed."
    exit 0
fi

mkdir -p "${OUTPUT_ROOT}"
cd "${REPO_ROOT}"

# Pre-prepare MNIST once in the main process to avoid race conditions when
# spawning multiple GPU workers simultaneously.
"${PYTHON_BIN}" -c "from datasets.mnist import prepare_mnist_root; prepare_mnist_root('data/mnist', True)"

FAILED=0

if [[ ${#GPU_LIST[@]} -le 1 ]]; then
    if [[ ${#GPU_LIST[@]} -eq 1 ]]; then
        SINGLE_GPU="${GPU_LIST[0]}"
    else
        SINGLE_GPU="${GPU:-}"
    fi
    for exp in "${TARGETS[@]}"; do
        if ! GPU="${SINGLE_GPU}" \
             OUTPUT_ROOT="${OUTPUT_ROOT}" \
             PYTHON_BIN="${PYTHON_BIN}" \
             GUIDANCE_SCALES="${GUIDANCE_SCALES}" \
             SOLVERS="${SOLVERS}" \
             SAMPLE_STEPS="${SAMPLE_STEPS}" \
             FID_NUM_SAMPLES="${FID_NUM_SAMPLES}" \
             SMOKE="${SMOKE}" \
             SKIP_DONE="${SKIP_DONE}" \
             bash "${SCRIPT_DIR}/run_one.sh" "${exp}"; then
            echo "ERROR: Experiment ${exp} failed!" >&2
            FAILED=1
        fi
    done
else
    # Portable dynamic work-stealing queue across multiple GPUs using mkdir lock.
    QUEUE_DIR="$(mktemp -d "${OUTPUT_ROOT}/.queue.XXXXXX")"
    QUEUE_FILE="${QUEUE_DIR}/jobs.txt"
    LOCK_DIR="${QUEUE_DIR}/lock"
    FAIL_FLAG="${QUEUE_DIR}/failed"
    trap 'rm -rf "${QUEUE_DIR}"' EXIT

    printf "%s\n" "${TARGETS[@]}" > "${QUEUE_FILE}"

    pop_job() {
        while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
            sleep 0.2
        done
        local next_job=""
        if [[ -s "${QUEUE_FILE}" ]]; then
            next_job="$(head -n 1 "${QUEUE_FILE}")"
            tail -n +2 "${QUEUE_FILE}" > "${QUEUE_FILE}.tmp"
            mv "${QUEUE_FILE}.tmp" "${QUEUE_FILE}"
        fi
        rmdir "${LOCK_DIR}"
        echo "${next_job}"
    }

    worker() {
        local gpu_id="$1"
        while true; do
            local exp
            exp="$(pop_job)"
            if [[ -z "${exp}" ]]; then
                break
            fi
            echo "[$(date)] [GPU ${gpu_id}] Starting ${exp} (log: ${OUTPUT_ROOT}/${exp}/run.log)"
            if ! GPU="${gpu_id}" \
                 OUTPUT_ROOT="${OUTPUT_ROOT}" \
                 PYTHON_BIN="${PYTHON_BIN}" \
                 GUIDANCE_SCALES="${GUIDANCE_SCALES}" \
                 SOLVERS="${SOLVERS}" \
                 SAMPLE_STEPS="${SAMPLE_STEPS}" \
                 FID_NUM_SAMPLES="${FID_NUM_SAMPLES}" \
                 SMOKE="${SMOKE}" \
                 SKIP_DONE="${SKIP_DONE}" \
                 bash "${SCRIPT_DIR}/run_one.sh" "${exp}" >/dev/null; then
                echo "[$(date)] [GPU ${gpu_id}] FAILED ${exp} (see ${OUTPUT_ROOT}/${exp}/run.log)" >&2
                touch "${FAIL_FLAG}"
            else
                echo "[$(date)] [GPU ${gpu_id}] Completed ${exp}"
            fi
        done
    }

    PIDS=()
    for gpu_id in "${GPU_LIST[@]}"; do
        worker "${gpu_id}" &
        PIDS+=("$!")
        # Stagger worker starts by 2s so timestamped train logs never collide.
        sleep 2
    done

    for pid in "${PIDS[@]}"; do
        wait "${pid}" || FAILED=1
    done
    if [[ -f "${FAIL_FLAG}" ]]; then
        FAILED=1
    fi
fi

echo ""
echo "Generating summary table..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize.py" --output-root "${OUTPUT_ROOT}"

if [[ "${FAILED}" != "0" ]]; then
    echo "WARNING: One or more experiments failed. Check individual run.log files under ${OUTPUT_ROOT}." >&2
    exit 1
fi
