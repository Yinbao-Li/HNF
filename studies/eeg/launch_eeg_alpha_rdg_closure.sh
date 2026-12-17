#!/usr/bin/env bash
# EEG Phase-B RDG named-α closure (instantaneous regime)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics/eeg_alpha_rdg_closure_v1
export PYTHONPATH=.
export RECFNO_DATA_ROOT="${RECFNO_DATA_ROOT:-/media/bob/Work/TRELLIS/field/data}"
nohup python -u studies/eeg/run_eeg_alpha_rdg_closure.py \
  --max-epochs 48 \
  --mine-seed 42 \
  --eval-seeds 43,44 \
  --device cuda \
  --output-dir outputs/propagation_dynamics/eeg_alpha_rdg_closure_v1 \
  > logs/eeg_alpha_rdg_closure_v1.log 2>&1 &
echo "pid=$!  log=logs/eeg_alpha_rdg_closure_v1.log"
