#!/usr/bin/env bash
# SST Phase-B H1c: wide-ℓ named RDG closure
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics/sst_alpha_rdg_closure_v3
export PYTHONPATH=.
export RECFNO_DATA_ROOT="${RECFNO_DATA_ROOT:-/media/bob/Work/TRELLIS/field/data}"
nohup python -u studies/propagation_dynamics/run_sst_alpha_reinject_closure.py \
  --length-scale 0.5 \
  --mine-seed 42 \
  --eval-seeds 43,44 \
  --max-windows 32 \
  --device cuda \
  --output-dir outputs/propagation_dynamics/sst_alpha_rdg_closure_v3 \
  > logs/sst_alpha_rdg_closure_v3.log 2>&1 &
echo "pid=$!  log=logs/sst_alpha_rdg_closure_v3.log"
