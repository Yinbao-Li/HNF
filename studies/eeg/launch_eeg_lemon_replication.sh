#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
LOG=logs/eeg_lemon_replication_v1.log
OUT=outputs/propagation_dynamics/eeg_lemon_replication_v1
nohup env PYTHONPATH=. python studies/eeg/run_eeg_lemon_replication.py \
  --max-epochs 96 --max-subjects 40 --seeds 42,43,44 --device cuda \
  --output-dir "$OUT" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "log: $LOG"
echo "watch: tail -f $LOG"
