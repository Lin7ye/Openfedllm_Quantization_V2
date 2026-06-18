#!/bin/bash
# ================================================================
# FedQAT-Math: Automated Experiment Pipeline (C0-C7)
#
# 4-GPU parallel execution, sequential batches.
# Common config: r=64, α=128, 56k data, 200 rounds, lr=5e-5
#
# Usage:
#   bash run_experiments.sh          # Run all experiments
#   bash run_experiments.sh dry      # Dry run (print commands only)
# ================================================================

set -euo pipefail

# ===== Common config =====
MODEL="/home/lingqing/tan/Qwen2.5-Math-7B"
OUTPUT_BASE="/home/lingqing/tan/OpenFedLLM/output/v3_c7"
LOG_DIR="${OUTPUT_BASE}/logs"
mkdir -p "${LOG_DIR}"

COMMON_ARGS="--model_name_or_path ${MODEL} \
  --dataset_sample 56407 \
  --peft_lora_r 64 \
  --peft_lora_alpha 128 \
  --learning_rate 5e-5 \
  --num_rounds 200 \
  --num_clients 4 \
  --sample_clients 4 \
  --split_strategy dirichlet_alpha=0.5 \
  --seq_length 8192 \
  --batch_size 2 \
  --gradient_accumulation_steps 16 \
  --max_steps 3 \
  --save_model_freq 50"

# ===== Experiment definitions =====
# ID|SCRIPT|EXTRA_ARGS|GPU
EXPERIMENTS=(
  "C0|main_cen_sft_v2.py|--v2_ablation A0 --output_dir ${OUTPUT_BASE}/C0_baseline|0"
  "C1|main_cen_sft_v2.py|--v2_ablation A1 --output_dir ${OUTPUT_BASE}/C1_static8bit|1"
  "C2|main_cen_sft_v2.py|--v2_ablation A2 --output_dir ${OUTPUT_BASE}/C2_static4bit|2"
  "C3|main_cen_sft_v3.py|--v3_ablation B1 --output_dir ${OUTPUT_BASE}/C3_v3_oba|3"
  "C4|main_cen_sft_v3.py|--v3_ablation B2 --output_dir ${OUTPUT_BASE}/C4_v3_blue|0"
  "C5|main_cen_sft_v3.py|--v3_ablation B3 --output_dir ${OUTPUT_BASE}/C5_v3_lqc|1"
  "C6|main_cen_sft_v3.py|--v3_ablation B4 --output_dir ${OUTPUT_BASE}/C6_v3_oba_blue|2"
  "C7|main_cen_sft_v3.py|--v3_ablation B5 --output_dir ${OUTPUT_BASE}/C7_v3_full|3"
)

DRY_RUN=false
if [[ "${1:-}" == "dry" ]]; then
  DRY_RUN=true
  echo "=== DRY RUN ==="
fi

run_experiment() {
  local entry="$1"
  IFS='|' read -r EXP_ID SCRIPT EXTRA_ARGS GPU_ID <<< "${entry}"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${EXP_ID} on GPU ${GPU_ID}..."

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "  [DRY] CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONUNBUFFERED=1 python ${SCRIPT} ${COMMON_ARGS} ${EXTRA_ARGS}"
    return 0
  fi

  CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  PYTHONUNBUFFERED=1 \
  python "${SCRIPT}" ${COMMON_ARGS} ${EXTRA_ARGS} \
    > "${LOG_DIR}/${EXP_ID}.log" 2>&1

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished ${EXP_ID}"
}

# ===== Batch 1: C0-C3 =====
echo "=============================================="
echo "  Batch 1: C0, C1, C2, C3"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

PIDS=()
for i in 0 1 2 3; do
  run_experiment "${EXPERIMENTS[$i]}" &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
  wait "${pid}" || echo "WARNING: PID ${pid} exited with error"
done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Batch 1 complete!"

# ===== Batch 2: C4-C7 =====
echo "=============================================="
echo "  Batch 2: C4, C5, C6, C7"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

PIDS=()
for i in 4 5 6 7; do
  run_experiment "${EXPERIMENTS[$i]}" &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
  wait "${pid}" || echo "WARNING: PID ${pid} exited with error"
done
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Batch 2 complete!"

# ===== Phase 3: Merge all LoRA checkpoints =====
echo ""
echo "=============================================="
echo "  Phase 3: Merging LoRA checkpoints"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

MERGE_GPU=0
for EXP in C0_baseline C1_static8bit C2_static4bit C3_v3_oba C4_v3_blue C5_v3_lqc C6_v3_oba_blue C7_v3_full; do
  DIR="${OUTPUT_BASE}/${EXP}"
  # Find the last checkpoint
  LAST_CKPT=$(ls -d ${DIR}/checkpoint-* 2>/dev/null | sort -t'-' -k2 -n | tail -1)
  if [[ -z "${LAST_CKPT}" ]]; then
    echo "  [SKIP] ${EXP}: no checkpoint found"
    continue
  fi
  MERGED="${LAST_CKPT}-full"
  if [[ -d "${MERGED}" ]]; then
    echo "  [SKIP] ${EXP}: already merged"
    continue
  fi
  echo "  [MERGE] ${EXP}: ${LAST_CKPT}"
  CUDA_VISIBLE_DEVICES=${MERGE_GPU} python /home/lingqing/tan/OpenFedLLM/utils/merge_lora.py \
    --base_model_path "${MODEL}" --lora_path "${LAST_CKPT}"
done

# ===== Phase 4: Evaluation (GPU 0=retrieval, GPU 1-3=eval) =====
echo ""
echo "=============================================="
echo "  Phase 4: REAL-Prover Evaluation"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# Start retrieval server on GPU 0
bash /home/lingqing/tan/OpenFedLLM/eval/start_retrieval_server.sh 0
sleep 10  # Wait for server warmup

# Evaluate models in batches of 3 (GPUs 1-3)
EVAL_EXP=()
for EXP in C0_baseline C1_static8bit C2_static4bit C3_v3_oba C4_v3_blue C5_v3_lqc C6_v3_oba_blue C7_v3_full; do
  DIR="${OUTPUT_BASE}/${EXP}"
  LAST_CKPT=$(ls -d ${DIR}/checkpoint-* 2>/dev/null | sort -t'-' -k2 -n | tail -1)
  [[ -n "${LAST_CKPT}" ]] && EVAL_EXP+=("${LAST_CKPT}|${EXP}")
done

for batch_start in $(seq 0 3 $((${#EVAL_EXP[@]}-1))); do
  PIDS=()
  for offset in 0 1 2; do
    idx=$((batch_start + offset))
    [[ $idx -ge ${#EVAL_EXP[@]} ]] && break
    entry="${EVAL_EXP[$idx]}"
    IFS='|' read -r CKPT EXP_NAME <<< "${entry}"
    GPU=$((offset + 1))
    bash /home/lingqing/tan/OpenFedLLM/eval/merge_and_eval.sh \
      "${CKPT}" "${EXP_NAME}" ${GPU} 64 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "${pid}" || echo "WARNING: eval PID ${pid} failed"
  done
done

# Stop retrieval server
bash /home/lingqing/tan/OpenFedLLM/eval/stop_retrieval_server.sh

# ===== Final Summary =====
echo ""
echo "=============================================="
echo "  ALL EXPERIMENTS + EVALUATION COMPLETE"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
for EXP in C0_baseline C1_static8bit C2_static4bit C3_v3_oba C4_v3_blue C5_v3_lqc C6_v3_oba_blue C7_v3_full; do
  DIR="${OUTPUT_BASE}/${EXP}"
  EVAL="${OUTPUT_BASE}/eval/${EXP}"
  if [[ -d "${EVAL}" ]]; then
    echo "  ${EXP}: training + evaluation done"
  elif [[ -d "${DIR}" ]]; then
    echo "  ${EXP}: training done, no evaluation"
  else
    echo "  ${EXP}: NOT FOUND"
  fi
done
