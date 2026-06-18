#!/bin/bash
# ==============================================================================
# QAT Model Evaluation Script
# ==============================================================================
# Evaluates QAT-trained models on FATE-M / minif2f using REAL-Prover.
#
# Usage:
#   conda activate realprover
#   bash evaluation/eval_qat_model.sh <model_path> [num_samples] [output_dir]
#
# Example:
#   bash evaluation/eval_qat_model.sh \
#       output/qat_sft/Qwen2.5-Math-7B_lora_r8a16_l512_state_tactic_pairs_20000_qat/fed_n=4_b=0/dirichlet/fedavg_i5_b4a4_None_lr2e-05/checkpoint-200 \
#       64 \
#       eval_results/qat_experiment_1
# ==============================================================================

set -e

# ===== Parse Arguments =====
MODEL_PATH=${1:?"Error: MODEL_PATH is required. Usage: $0 <model_path> [num_samples] [output_dir]"}
NUM_SAMPLES=${2:-64}
OUTPUT_DIR=${3:-"eval_results/qat_$(date +%Y%m%d_%H%M%S)"}

# ===== Configuration =====
REALPROVER_DIR="REAL-Prover/Realprover"
TEMPLATE_CONFIG="${REALPROVER_DIR}/experiment/examples/eval_qat_template.toml"
DATA_PATH="${REALPROVER_DIR}/data/minif2f_valid_fixed.jsonl"
RESULTS_FILE="${OUTPUT_DIR}/results.json"

# ===== Setup =====
mkdir -p "${OUTPUT_DIR}"

echo "=========================================================================="
echo "QAT Model Evaluation"
echo "=========================================================================="
echo "Model: ${MODEL_PATH}"
echo "Num Samples: ${NUM_SAMPLES}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================================================="

# ===== Check model exists =====
if [ ! -d "${MODEL_PATH}" ]; then
    echo "Error: Model path does not exist: ${MODEL_PATH}"
    exit 1
fi

# ===== Generate dynamic TOML config =====
CONFIG_FILE="${OUTPUT_DIR}/eval_config.toml"
cat > "${CONFIG_FILE}" << EOF
info = "qat_evaluation_$(date +%Y%m%d_%H%M%S)"

[model]
prover_model_id = "qwen7b-qat"
prover_model_path = "${MODEL_PATH}"
prover_model_params = { temperature = 1.5, max_tokens = 256, top_p = 0.9, logprobs = 1 }
is_incontext = true
template = 'qwen'
use_retrieval = false

[data]
data_id = "minif2f_valid"
data_path = "${DATA_PATH}"

[search]
num_samples = ${NUM_SAMPLES}
max_depth = 128
max_calls = 1024
max_retries = ${NUM_SAMPLES}
max_nodes = 1024
abandon_if_contain = ["sorry", "admit", "apply?"]

[beam_search_params]
use_beam_search = true
beam_width = 3

[mcts_params]
use_mcts_search = true
sim_depth = 0
c_puct = 10.0
c_score = 1.0
c_expansion_fail_penalty = 30.0
max_root_expansion = 5
EOF

echo "[INFO] Generated config: ${CONFIG_FILE}"

# ===== Run REAL-Prover evaluation =====
echo "[INFO] Starting REAL-Prover evaluation..."
cd "${REALPROVER_DIR}"

python experiment/run.py \
    --config "../../${CONFIG_FILE}" \
    2>&1 | tee "../../${OUTPUT_DIR}/eval_log.txt"

cd ../..

# ===== Copy results =====
# REAL-Prover saves results in its own output directory
# Find and copy the latest results
REALPROVER_OUTPUT=$(ls -td Real-Prover/Realprover/output/*/ 2>/dev/null | head -1)
if [ -n "${REALPROVER_OUTPUT}" ]; then
    cp -r "${REALPROVER_OUTPUT}" "${OUTPUT_DIR}/realprover_output"
    echo "[INFO] Copied REAL-Prover output to ${OUTPUT_DIR}/realprover_output"
fi

echo "=========================================================================="
echo "Evaluation completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================================================="
