#!/usr/bin/env bash
# HDD pilot v3: weak frozen residual-H (c2f) vs Gaussian, event+STEAD-noise denoise.
set -euo pipefail
HNF="$(cd "$(dirname "$0")/../.." && pwd)"
HDD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HNF"
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-8}"
T="${T:-4}"
DIM="${DIM:-96}"
ROOT="$HDD/results/pilot_v3"
mkdir -p "$ROOT" "$HDD/outputs/huygens_pilot_v3" "$HDD/outputs/gaussian_pilot_v3"

echo "[hdd-v3] huygens train $(date -Iseconds)" | tee "$ROOT/run.log"
python -u "$HDD/tools/train_huygens_degradation_diffusion.py" \
  --mode huygens --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --dim "$DIM" --freeze-huygens --h-mix-alpha 0.25 --physics-prob 0.5 \
  --init-c2f-huygens "$HNF/outputs/stead_c2f_imp_RSP/last.pt" \
  --device cuda \
  --output-dir "$HDD/outputs/huygens_pilot_v3" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v3] gaussian train $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/train_huygens_degradation_diffusion.py" \
  --mode gaussian --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --dim "$DIM" --no-init-c2f \
  --device cuda \
  --output-dir "$HDD/outputs/gaussian_pilot_v3" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v3] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/eval_hdd_pilot.py" \
  --huygens "$HDD/outputs/huygens_pilot_v3/best.pt" \
  --gaussian "$HDD/outputs/gaussian_pilot_v3/best.pt" \
  --picker "$HNF/outputs/stead_c2f_imp_RSP/last.pt" \
  --device cuda \
  --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd-v3] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
