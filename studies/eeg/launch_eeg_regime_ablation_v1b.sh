#!/usr/bin/env bash
# Re-run only unstable priors after v1b numerical fixes; merge with v1 winners.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
LOG=logs/eeg_propagation_regime_ablation_v1b.log
OUT=outputs/propagation_dynamics/eeg_regime_ablation_v1b
nohup env PYTHONPATH=. python studies/eeg/run_eeg_propagation_regime_ablation.py \
  --max-epochs 128 --seeds 42,43,44 --horizon 5 --device cuda \
  --priors instantaneous,wave \
  --output-dir "$OUT" \
  > "$LOG" 2>&1 &
echo "PID=$!"
echo "log: $LOG"
echo "After done, merge: PYTHONPATH=. python studies/eeg/merge_eeg_regime_ablation_v1b.py"
