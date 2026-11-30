#!/usr/bin/env bash
# Evaluate a trained checkpoint on MNIST test split with Euler-30 and Heun-30
# across guidance scales (default: w=1.0).
#
# Usage:
#   bash scripts/ablation_cross/eval_one.sh <exp_id> [ckpt_path]
#
# Examples:
#   bash scripts/ablation_cross/eval_one.sh 06
#   bash scripts/ablation_cross/eval_one.sh 02_ind_linear_contrastive /path/to/checkpoint.pth
#   GPU=0 SOLVERS="heun" bash scripts/ablation_cross/eval_one.sh 02 /path/to/checkpoint.pth

set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash $0 <exp_id> [ckpt_path]" >&2
    exit 1
fi

EXP_NAME="$(resolve_exp_name "$1")"
CONFIG_PATH="$(exp_config_path "${EXP_NAME}")"
OUT_DIR="${OUTPUT_ROOT}/${EXP_NAME}"
mkdir -p "${OUT_DIR}"

if [[ -n "${GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU}"
fi

CKPT_PATH="${2:-}"
if [[ -z "${CKPT_PATH}" ]]; then
    CKPT_PATH="$(ls -t "${OUT_DIR}"/checkpoints/checkpoint-best-epoch=*.pth 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "${CKPT_PATH}" || ! -f "${CKPT_PATH}" ]]; then
    echo "ERROR: Checkpoint not found for ${EXP_NAME} (searched '${OUT_DIR}/checkpoints/checkpoint-best-epoch=*.pth')." >&2
    exit 1
fi

EVAL_STEPS="${SAMPLE_STEPS}"
EVAL_NUM_SAMPLES="${FID_NUM_SAMPLES}"
if [[ "${SMOKE:-0}" == "1" ]]; then
    EVAL_STEPS=5
    EVAL_NUM_SAMPLES=100
fi

JSON_FILE="${OUT_DIR}/eval_results.json"
SUMMARY_TXT="${OUT_DIR}/eval_summary.txt"

cd "${REPO_ROOT}"

echo "=================================================================="
echo "[$(date)] EVAL ${EXP_NAME}"
echo "  config=${CONFIG_PATH}"
echo "  ckpt=${CKPT_PATH}"
echo "  solvers=${SOLVERS} | steps=${EVAL_STEPS} | w=${GUIDANCE_SCALES} | n=${EVAL_NUM_SAMPLES}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<default>}"
echo "=================================================================="

{
    echo ""
    echo "=== ${EXP_NAME} ($(date)) ==="
    echo "Config: ${CONFIG_PATH}"
    echo "Checkpoint: ${CKPT_PATH}"
    echo "Steps: ${EVAL_STEPS}, NumSamples: ${EVAL_NUM_SAMPLES}, Split: test"
} >> "${SUMMARY_TXT}"

for W in ${GUIDANCE_SCALES}; do
    for SOLVER in ${SOLVERS}; do
        EXTRA_EVAL_ARGS=()
        SIGMA_TAG=""
        if [[ "${SOLVER}" == "euler_maruyama" ]]; then
            if [[ -n "${SDE_SIGMA:-}" ]]; then
                EXTRA_EVAL_ARGS+=(--sde_sigma "${SDE_SIGMA}")
            fi
            if [[ -n "${SDE_SIGMA_MODE:-}" ]]; then
                EXTRA_EVAL_ARGS+=(--sde_sigma_mode "${SDE_SIGMA_MODE}")
            fi
            if [[ -n "${SDE_SCORE_DRIFT:-}" ]]; then
                EXTRA_EVAL_ARGS+=(--sde_score_drift "${SDE_SCORE_DRIFT}")
            fi
            if [[ -n "${SDE_DENOISE_LAST_STEP:-}" ]]; then
                EXTRA_EVAL_ARGS+=(--sde_denoise_last_step "${SDE_DENOISE_LAST_STEP}")
            fi
            SIGMA_TAG=" | sigma=${SDE_SIGMA:-default} mode=${SDE_SIGMA_MODE:-const} score_drift=${SDE_SCORE_DRIFT:-0} denoise_last=${SDE_DENOISE_LAST_STEP:-1}"
        fi
        echo "[$(date)] Evaluating ${EXP_NAME} | solver=${SOLVER}-${EVAL_STEPS} | w=${W}${SIGMA_TAG} | n=${EVAL_NUM_SAMPLES}"
        EVAL_OUT="$("${PYTHON_BIN}" -u evaluate.py \
            --config "${CONFIG_PATH}" \
            --solver "${SOLVER}" \
            --sample_steps "${EVAL_STEPS}" \
            --guidance_scale "${W}" \
            --fid_num_samples "${EVAL_NUM_SAMPLES}" \
            --fid_real_split test \
            --ckpt "${CKPT_PATH}" \
            ${EXTRA_EVAL_ARGS[@]+"${EXTRA_EVAL_ARGS[@]}"})"
        echo "${EVAL_OUT}"

        RES_LINE="$(echo "${EVAL_OUT}" | grep "^Results:" || true)"
        echo "  ${SOLVER}-${EVAL_STEPS} (w=${W}${SIGMA_TAG}): ${RES_LINE}" >> "${SUMMARY_TXT}"

        "${PYTHON_BIN}" - "${JSON_FILE}" "${EXP_NAME}" "${CONFIG_PATH}" "${CKPT_PATH}" "${SOLVER}" "${EVAL_STEPS}" "${W}" "${EVAL_NUM_SAMPLES}" "${RES_LINE}" "${SDE_SIGMA:-}" "${SDE_SIGMA_MODE:-const}" "${SDE_SCORE_DRIFT:-0}" "${SDE_DENOISE_LAST_STEP:-1}" <<'PYEOF'
import ast
import datetime
import json
import os
import sys

(
    json_file,
    exp_name,
    config_path,
    ckpt_path,
    solver,
    steps,
    w,
    n_samples,
    res_line,
    sde_sigma,
    sde_sigma_mode,
    sde_score_drift,
    sde_denoise_last_step,
) = sys.argv[1:14]
data = {}
if os.path.isfile(json_file):
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}

fid_val = None
if res_line.startswith("Results:"):
    try:
        parsed = ast.literal_eval(res_line.split("Results:", 1)[1].strip())
        if isinstance(parsed, dict) and "fid" in parsed:
            fid_val = float(parsed["fid"])
    except Exception:
        fid_val = None

data["exp_name"] = exp_name
data["config"] = config_path
data["checkpoint"] = ckpt_path
data["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
results = data.setdefault("results", {})
key = f"w={w}"
w_entry = results.setdefault(key, {})
entry = {
    "solver": solver,
    "steps": int(steps),
    "guidance_scale": float(w),
    "num_samples": int(n_samples),
    "fid": fid_val,
}
if solver == "euler_maruyama":
    if sde_sigma:
        entry["sde_sigma"] = float(sde_sigma)
    entry["sde_sigma_mode"] = str(sde_sigma_mode)
    entry["sde_score_drift"] = bool(int(sde_score_drift))
    entry["sde_denoise_last_step"] = bool(int(sde_denoise_last_step))
w_entry[f"{solver}_{steps}"] = entry

with open(json_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
PYEOF
    done
done

echo "[$(date)] Saved evaluation summary to ${SUMMARY_TXT} and ${JSON_FILE}"
