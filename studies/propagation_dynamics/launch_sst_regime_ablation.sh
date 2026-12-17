#!/usr/bin/env bash
# SST Domain-III regime ablation (expect diffusion / graph_diffusion).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs outputs/propagation_dynamics/sst_regime_ablation_v1
export PYTHONPATH=.
export RECFNO_DATA_ROOT="${RECFNO_DATA_ROOT:-/media/bob/Work/TRELLIS/field/data}"
nohup python -u studies/propagation_dynamics/run_sst_propagation_regime_ablation.py \
  --split val \
  --max-windows 64 \
  --seq-len 52 \
  --stride 4 \
  --seeds 42,43,44 \
  --device cuda \
  --output-dir outputs/propagation_dynamics/sst_regime_ablation_v1 \
  > logs/sst_regime_ablation_v1.log 2>&1 &
echo "pid=$!  log=logs/sst_regime_ablation_v1.log"
