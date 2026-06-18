#!/bin/bash
# ==============================================================================
# Merge LoRA + Run REAL-Prover Evaluation
# Usage: bash eval/merge_and_eval.sh <checkpoint_path> <exp_name> [gpu_id] [num_samples]
# ==============================================================================
set -euo pipefail

CHECKPOINT=${1:?"Usage: $0 <checkpoint_path> <exp_name> [gpu_id] [num_samples]"}
EXP_NAME=${2:?"Usage: $0 <checkpoint_path> <exp_name> [gpu_id] [num_samples]"}
GPU_ID=${3:-0}
NUM_SAMPLES=${4:-64}
BASE_MODEL="/home/lingqing/tan/Qwen2.5-Math-7B"
REALPROVER_DIR="/home/lingqing/tan/OpenFedLLM/REAL-Prover/Realprover"
EVAL_DIR="/home/lingqing/tan/OpenFedLLM/output/v3_c7/eval"

mkdir -p "${EVAL_DIR}/${EXP_NAME}"

# ===== Step 1: Merge LoRA =====
MERGED_PATH="${CHECKPOINT}-full"
if [[ -d "${MERGED_PATH}" ]]; then
    echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Already merged: ${MERGED_PATH}"
else
    echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Merging LoRA..."
    python /home/lingqing/tan/OpenFedLLM/utils/merge_lora.py \
        --base_model_path "${BASE_MODEL}" \
        --lora_path "${CHECKPOINT}"
    echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Merge complete: ${MERGED_PATH}"
fi

# ===== Step 2: Generate TOML config =====
CONFIG_FILE="${EVAL_DIR}/${EXP_NAME}/eval_config.toml"
cat > "${CONFIG_FILE}" << EOF
info = "${EXP_NAME}_eval"

[model]
prover_model_id = "${EXP_NAME}"
prover_model_path = "${MERGED_PATH}"
prover_model_params = { temperature = 1.5, max_tokens = 256, top_p = 0.9, logprobs = 1 }
is_incontext = true
template = 'qwen'
use_retrieval = true

[data]
data_id = "minif2f_valid"
data_path = "data/minif2f_valid_fixed.jsonl"

[search]
num_samples = ${NUM_SAMPLES}
max_depth = 128
max_calls = 1024
max_retries = 64
max_nodes = 1024
abandon_if_contain = ["sorry", "admit", "apply?"]

[beam_search_params]
use_beam_search = false
beam_width = 3

[mcts_params]
use_mcts_search = false
sim_depth = 0
c_puct = 10.0
c_score = 1.0
c_expansion_fail_penalty = 30.0
max_root_expansion = 5
EOF

# ===== Step 3: Run evaluation =====
echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Starting evaluation (GPU ${GPU_ID}, ${NUM_SAMPLES} samples)..."
cd "${REALPROVER_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python experiment/run.py \
    --config "../../${CONFIG_FILE}" \
    2>&1 | tee "../../${EVAL_DIR}/${EXP_NAME}/eval_log.txt"

cd /home/lingqing/tan/OpenFedLLM

# ===== Step 4: Copy results =====
REALPROVER_OUTPUT=$(ls -td REAL-Prover/Realprover/experiment/logs/*/*${EXP_NAME}*/ 2>/dev/null | head -1)
if [[ -n "${REALPROVER_OUTPUT}" ]]; then
    cp -r "${REALPROVER_OUTPUT}" "${EVAL_DIR}/${EXP_NAME}/realprover_results"
    echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Results copied to ${EVAL_DIR}/${EXP_NAME}/realprover_results"
fi

echo "[$(date '+%H:%M:%S')] [${EXP_NAME}] Evaluation complete!"
