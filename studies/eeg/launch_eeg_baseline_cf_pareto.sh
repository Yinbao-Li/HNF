#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
LOG=logs/eeg_baseline_cf_pareto_v1.log
OUT=outputs/propagation_dynamics/eeg_baseline_cf_pareto_v1
nohup env PYTHONPATH=. python studies/eeg/run_eeg_baseline_cf_pareto.py \
  --max-epochs 128 --seeds 42,43,44 --horizon 5 --device cuda \
  --output-dir "$OUT" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "log: $LOG"
echo "after done: PYTHONPATH=. python studies/eeg/plot_eeg_mechanism_mse_pareto.py"
