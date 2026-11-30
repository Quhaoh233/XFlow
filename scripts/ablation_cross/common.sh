#!/usr/bin/env bash
# Shared helpers for XFlow 2x2x2x2 cross-setting ablation experiments.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Prevent OpenBLAS / OMP thread oversubscription on many-core CPU servers
# (critical for scipy.linalg.sqrtm during FID evaluation).
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/ablation_cross}"
GUIDANCE_SCALES="${GUIDANCE_SCALES:-1.0}"
SOLVERS="${SOLVERS:-euler heun euler_maruyama}"
SDE_SIGMA="${SDE_SIGMA:-0.01}"
SDE_SIGMA_MODE="${SDE_SIGMA_MODE:-const}"
SDE_SCORE_DRIFT="${SDE_SCORE_DRIFT:-0}"
SDE_DENOISE_LAST_STEP="${SDE_DENOISE_LAST_STEP:-1}"
SAMPLE_STEPS="${SAMPLE_STEPS:-30}"
FID_NUM_SAMPLES="${FID_NUM_SAMPLES:-10000}"

ALL_CROSS_EXPS=(
    "01_ind_linear_cfm"
    "02_ind_linear_contrastive"
    "03_cond_linear_cfm"
    "04_cond_linear_contrastive"
    "05_ind_triangle_cfm"
    "06_ind_triangle_contrastive"
    "07_cond_triangle_cfm"
    "08_cond_triangle_contrastive"
    "09_ot_linear_cfm"
    "10_ot_linear_contrastive"
    "11_ot_triangle_cfm"
    "12_ot_triangle_contrastive"
    "13_ind_linear_sc"
    "14_ind_triangle_sc"
    "15_ind_brownian_cfm"
)

# Resolve short IDs (e.g. "6", "06", "06_ind_triangle_contrastive") to canonical experiment name.
resolve_exp_name() {
    local raw="$1"
    case "$raw" in
        1|01|01_ind_linear_cfm)           echo "01_ind_linear_cfm" ;;
        2|02|02_ind_linear_contrastive)   echo "02_ind_linear_contrastive" ;;
        3|03|03_cond_linear_cfm)          echo "03_cond_linear_cfm" ;;
        4|04|04_cond_linear_contrastive)  echo "04_cond_linear_contrastive" ;;
        5|05|05_ind_triangle_cfm)         echo "05_ind_triangle_cfm" ;;
        6|06|06_ind_triangle_contrastive) echo "06_ind_triangle_contrastive" ;;
        7|07|07_cond_triangle_cfm)        echo "07_cond_triangle_cfm" ;;
        8|08|08_cond_triangle_contrastive) echo "08_cond_triangle_contrastive" ;;
        9|09|09_ot_linear_cfm)            echo "09_ot_linear_cfm" ;;
        10|10_ot_linear_contrastive)      echo "10_ot_linear_contrastive" ;;
        11|11_ot_triangle_cfm)            echo "11_ot_triangle_cfm" ;;
        12|12_ot_triangle_contrastive)    echo "12_ot_triangle_contrastive" ;;
        13|13_ind_linear_sc)              echo "13_ind_linear_sc" ;;
        14|14_ind_triangle_sc)            echo "14_ind_triangle_sc" ;;
        15|15_ind_brownian_cfm)           echo "15_ind_brownian_cfm" ;;
        *)
            echo "ERROR: Unknown experiment ID '${raw}'." >&2
            echo "Valid IDs: 01..15 or full names (${ALL_CROSS_EXPS[*]})" >&2
            return 1
            ;;
    esac
}

exp_config_path() {
    local exp_name="$1"
    echo "${REPO_ROOT}/configs/ablation_cross/${exp_name}.yaml"
}
