#!/bin/bash
# Stop REAL-Prover retrieval server
SERVER_PID_FILE="/tmp/realprover_server.pid"
if [[ -f "${SERVER_PID_FILE}" ]]; then
    PID=$(cat "${SERVER_PID_FILE}")
    kill "${PID}" 2>/dev/null && echo "Server stopped (PID=${PID})" || echo "Server not running"
    rm -f "${SERVER_PID_FILE}"
else
    echo "No server PID file found"
fi
