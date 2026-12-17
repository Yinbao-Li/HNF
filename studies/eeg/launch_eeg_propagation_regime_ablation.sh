#!/usr/bin/env bash
# Launch EEG Propagation-Dynamics prior ablation (fair regime compare).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
LOG=logs/eeg_propagation_regime_ablation_v1.log
OUT=outputs/propagation_dynamics/eeg_regime_ablation_v1
nohup env PYTHONPATH=. python studies/eeg/run_eeg_propagation_regime_ablation.py \
  --max-epochs 128 --seeds 42,43,44 --horizon 5 --device cuda \
  --output-dir "$OUT" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "log:  $(pwd)/$LOG"
echo "out:  $(pwd)/$OUT"
echo "tail: tail -f $LOG"
