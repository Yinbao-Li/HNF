#!/usr/bin/env bash
# HDD pilot: matched-budget Huygens vs Gaussian degradation + pick eval.
set -euo pipefail
cd "$(dirname "$0")/.."
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-8}"
T="${T:-8}"
ROOT=results/hdd/pilot_v1
mkdir -p "$ROOT" outputs/hdd_huygens_pilot outputs/hdd_gaussian_pilot

echo "[hdd] huygens train $(date -Iseconds)" | tee "$ROOT/run.log"
python -u tools/train_huygens_degradation_diffusion.py \
  --mode huygens --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --device cuda \
  --output-dir outputs/hdd_huygens_pilot \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd] gaussian train $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u tools/train_huygens_degradation_diffusion.py \
  --mode gaussian --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --timesteps "$T" --device cuda \
  --output-dir outputs/hdd_gaussian_pilot \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u tools/eval_hdd_pilot.py \
  --huygens outputs/hdd_huygens_pilot/best.pt \
  --gaussian outputs/hdd_gaussian_pilot/best.pt \
  --picker outputs/stead_c2f_imp_RSP/last.pt \
  --device cuda \
  --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[hdd] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
