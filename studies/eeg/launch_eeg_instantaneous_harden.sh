#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
LOG=logs/eeg_instantaneous_harden_v1.log
OUT=outputs/propagation_dynamics/eeg_instantaneous_harden_v1
nohup env PYTHONPATH=. python studies/eeg/run_eeg_instantaneous_harden.py \
  --max-epochs 128 --seeds 42,43,44,45,46 --horizon 5 --device cuda \
  --bootstrap 1000 \
  --output-dir "$OUT" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "log: $LOG"
echo "out: $OUT"
echo "watch: tail -f $LOG"
