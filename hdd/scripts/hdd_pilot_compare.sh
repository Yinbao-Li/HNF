#!/usr/bin/env bash
# HDD pilot v2: event+STEAD-noise denoise, Huygens vs Gaussian matched budget.
set -euo pipefail
HNF="$(cd "$(dirname "$0")/../.." && pwd)"
HDD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HNF"
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-8}"
T="${T:-8}"
ROOT="$HDD/results/pilot_v2"
mkdir -p "$ROOT" "$HDD/outputs/huygens_pilot" "$HDD/outputs/gaussian_pilot"

echo "[hdd-v2] huygens train $(date -Iseconds)" | tee "$ROOT/run.log"
python -u "$HDD/tools/train_huygens_degradation_diffusion.py" \
  --mode huygens --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --device cuda \
  --output-dir "$HDD/outputs/huygens_pilot" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v2] gaussian train $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/train_huygens_degradation_diffusion.py" \
  --mode gaussian --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --device cuda \
  --output-dir "$HDD/outputs/gaussian_pilot" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v2] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/eval_hdd_pilot.py" \
  --huygens "$HDD/outputs/huygens_pilot/best.pt" \
  --gaussian "$HDD/outputs/gaussian_pilot/best.pt" \
  --picker "$HNF/outputs/stead_c2f_imp_RSP/last.pt" \
  --device cuda \
  --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v2] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
