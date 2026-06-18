#!/bin/bash
# ==============================================================================
# QAT Batch Evaluation and Comparison
# ==============================================================================
# Evaluates multiple QAT models and generates a comparison report.
#
# Usage:
#   conda activate realprover
#   bash evaluation/eval_qat_batch.sh <config_file>
#
# Config file format (one model per line):
#   <model_path> <model_name> <num_samples>
#
# Example config (eval_qat_models.txt):
#   output/qat_sft/.../checkpoint-200 QAT-8bit-4bit 64
#   output/sft/.../checkpoint-200 Baseline-FP32 64
# ==============================================================================

set -e

CONFIG_FILE=${1:?"Error: CONFIG_FILE is required. Usage: $0 <config_file>"}
RESULTS_DIR="eval_results/batch_$(date +%Y%m%d_%H%M%S)"
SUMMARY_FILE="${RESULTS_DIR}/comparison_summary.txt"

mkdir -p "${RESULTS_DIR}"

echo "=========================================================================="
echo "QAT Batch Evaluation"
echo "=========================================================================="
echo "Config: ${CONFIG_FILE}"
echo "Results: ${RESULTS_DIR}"
echo "=========================================================================="

# ===== Process each model =====
MODEL_COUNT=0
while IFS=' ' read -r MODEL_PATH MODEL_NAME NUM_SAMPLES; do
    # Skip comments and empty lines
    [[ "${MODEL_PATH}" =~ ^#.*$ || -z "${MODEL_PATH}" ]] && continue

    MODEL_COUNT=$((MODEL_COUNT + 1))
    MODEL_DIR="${RESULTS_DIR}/${MODEL_NAME}"

    echo ""
    echo ">> Evaluating Model ${MODEL_COUNT}: ${MODEL_NAME}"
    echo "   Path: ${MODEL_PATH}"
    echo "   Samples: ${NUM_SAMPLES}"

    # Run evaluation
    bash evaluation/eval_qat_model.sh "${MODEL_PATH}" "${NUM_SAMPLES}" "${MODEL_DIR}"

done < "${CONFIG_FILE}"

# ===== Generate comparison summary =====
echo ""
echo "=========================================================================="
echo "Comparison Summary"
echo "=========================================================================="
echo "Models evaluated: ${MODEL_COUNT}"
echo ""

echo "QAT Batch Evaluation Summary" > "${SUMMARY_FILE}"
echo "============================" >> "${SUMMARY_FILE}"
echo "Date: $(date)" >> "${SUMMARY_FILE}"
echo "Models evaluated: ${MODEL_COUNT}" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"

# Find pass@N results from each model directory
for MODEL_DIR in "${RESULTS_DIR}"/*/; do
    if [ -d "${MODEL_DIR}" ]; then
        MODEL_NAME=$(basename "${MODEL_DIR}")
        echo "--- ${MODEL_NAME} ---" >> "${SUMMARY_FILE}"

        # Look for results files
        if [ -f "${MODEL_DIR}/realprover_output/results.json" ]; then
            echo "Results: $(cat "${MODEL_DIR}/realprover_output/results.json")" >> "${SUMMARY_FILE}"
        elif [ -f "${MODEL_DIR}/eval_log.txt" ]; then
            # Extract pass@N from log
            PASS_RATE=$(grep -o "pass@[0-9]*: [0-9.]*" "${MODEL_DIR}/eval_log.txt" | tail -1)
            if [ -n "${PASS_RATE}" ]; then
                echo "Result: ${PASS_RATE}" >> "${SUMMARY_FILE}"
            fi
        fi
        echo "" >> "${SUMMARY_FILE}"
    fi
done

cat "${SUMMARY_FILE}"

echo ""
echo "=========================================================================="
echo "Batch evaluation completed!"
echo "Summary: ${SUMMARY_FILE}"
echo "=========================================================================="
