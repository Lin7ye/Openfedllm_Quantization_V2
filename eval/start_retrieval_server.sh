#!/bin/bash
# ==============================================================================
# Start REAL-Prover LeanSearch-PS retrieval server on a given GPU
# Usage: bash eval/start_retrieval_server.sh [gpu_id]
# ==============================================================================
set -euo pipefail

GPU_ID=${1:-1}
SERVER_PID_FILE="/tmp/realprover_server.pid"

# Kill existing server if any
if [[ -f "${SERVER_PID_FILE}" ]]; then
    OLD_PID=$(cat "${SERVER_PID_FILE}")
    kill "${OLD_PID}" 2>/dev/null || true
    rm -f "${SERVER_PID_FILE}"
    sleep 2
fi

echo "[$(date '+%H:%M:%S')] Starting retrieval server on GPU ${GPU_ID}..."
cd /home/lingqing/tan/OpenFedLLM/REAL-Prover/Realprover

CUDA_VISIBLE_DEVICES="${GPU_ID}" python server.py &
SERVER_PID=$!
echo "${SERVER_PID}" > "${SERVER_PID_FILE}"

# Wait for server to be ready
for i in $(seq 1 30); do
    if curl -s http://127.0.0.1:8080/ >/dev/null 2>&1; then
        echo "[$(date '+%H:%M:%S')] Retrieval server ready (PID=${SERVER_PID})"
        exit 0
    fi
    sleep 2
done

echo "[$(date '+%H:%M:%S')] WARNING: Server may not be ready yet, continuing..."
