#!/bin/bash
set -Eeuo pipefail

LOG_FILE="./log/log_$(date +%Y%m%d_%H%M%S).txt"
export PYTHONUNBUFFERED=1            # 파이썬 전역 언버퍼
nohup stdbuf -oL -eL python -u main.py >> "$LOG_FILE" 2>&1 &

echo "Started main.py (PID: $!)"
echo "Logging to $LOG_FILE"
