#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics
nohup env PYTHONPATH=. python studies/eeg/run_eeg_dist_only_cf.py \
  --max-epochs 128 --seeds 42,43,44 --device cuda \
  --output-dir outputs/propagation_dynamics/eeg_dist_only_cf_v1 \
  > logs/eeg_dist_only_cf_v1.log 2>&1 &
echo "PID=$!"
echo "tail -f logs/eeg_dist_only_cf_v1.log"
