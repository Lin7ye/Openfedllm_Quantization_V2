#!/bin/bash
# ================================================================
# C7 Validation: Train → Merge → Evaluate
# GPU 0: Train + Merge + Eval
# GPU 1: Retrieval server
# ================================================================
set -euo pipefail

OUTPUT="/home/lingqing/tan/OpenFedLLM/output/v3_c7/C7_validation"
BASE_MODEL="/home/lingqing/tan/Qwen2.5-Math-7B"
EVAL_DIR="/home/lingqing/tan/OpenFedLLM/output/v3_c7/eval"
mkdir -p "${OUTPUT}/logs" "${EVAL_DIR}"

# ===== Phase 1: Training =====
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Phase 1: Training on GPU 0..."
echo "  Config: r=64, 56k data, 5 rounds, 4 clients"

CUDA_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
python /home/lingqing/tan/OpenFedLLM/main_cen_sft_v3.py \
  --model_name_or_path "${BASE_MODEL}" \
  --dataset_sample 56407 \
  --peft_lora_r 64 \
  --peft_lora_alpha 128 \
  --learning_rate 5e-5 \
  --num_rounds 5 \
  --num_clients 4 \
  --sample_clients 4 \
  --split_strategy dirichlet_alpha=0.5 \
  --seq_length 8192 \
  --batch_size 2 \
  --gradient_accumulation_steps 16 \
  --max_steps 3 \
  --save_model_freq 5 \
  --v3_ablation B5 \
  --output_dir "${OUTPUT}" \
  > "${OUTPUT}/logs/C7_val.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training complete!"

# ===== Phase 2: Training output verification =====
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Verifying training outputs..."
PASS=0; FAIL=0
for f in convergence_statistics.csv aggregation_variance_analysis.csv; do
  [[ -f "${OUTPUT}/${f}" ]] && { echo "  [PASS] ${f}"; ((PASS++)); } || { echo "  [FAIL] ${f}"; ((FAIL++)); }
done
if [[ -f "${OUTPUT}/convergence_statistics.csv" ]]; then
  ROWS=$(tail -n +2 "${OUTPUT}/convergence_statistics.csv" | wc -l)
  [[ "$ROWS" -eq 6 ]] && { echo "  [PASS] convergence rows: ${ROWS}"; ((PASS++)); } \
    || { echo "  [FAIL] convergence rows: ${ROWS} (expected 6)"; ((FAIL++)); }
fi
echo "  Training: ${PASS} PASS, ${FAIL} FAIL"

# ===== Phase 3: Merge LoRA =====
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Phase 2: Merging LoRA checkpoint..."
MERGED_PATH="${OUTPUT}/checkpoint-5-full"
if [[ -d "${MERGED_PATH}" ]]; then
  echo "  [SKIP] Already merged: ${MERGED_PATH}"
else
  CUDA_VISIBLE_DEVICES=0 python /home/lingqing/tan/OpenFedLLM/utils/merge_lora.py \
    --base_model_path "${BASE_MODEL}" \
    --lora_path "${OUTPUT}/checkpoint-5"
  echo "  [DONE] Merged: ${MERGED_PATH}"
fi

# ===== Phase 4: Start retrieval server on GPU 1 =====
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Phase 3: Starting retrieval server on GPU 1..."
chmod +x /home/lingqing/tan/OpenFedLLM/eval/start_retrieval_server.sh
bash /home/lingqing/tan/OpenFedLLM/eval/start_retrieval_server.sh 1

# ===== Phase 5: Evaluation on GPU 0 =====
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Phase 4: Running REAL-Prover evaluation on GPU 0..."
chmod +x /home/lingqing/tan/OpenFedLLM/eval/merge_and_eval.sh
bash /home/lingqing/tan/OpenFedLLM/eval/merge_and_eval.sh \
  "${OUTPUT}/checkpoint-5" "C7_validation" 0 64

# ===== Phase 6: Stop retrieval server =====
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stopping retrieval server..."
bash /home/lingqing/tan/OpenFedLLM/eval/stop_retrieval_server.sh

# ===== Summary =====
echo ""
echo "=============================================="
echo "  C7 VALIDATION COMPLETE"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo "  Training outputs: ${OUTPUT}/"
echo "  Eval outputs:     ${EVAL_DIR}/C7_validation/"
echo "=============================================="
