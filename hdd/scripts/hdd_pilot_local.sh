#!/usr/bin/env bash
# HDD local track: physical-degradation diffusion on P±2s windows.
set -euo pipefail
HNF="$(cd "$(dirname "$0")/../.." && pwd)"
HDD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HNF"
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-16}"
ROOT="$HDD/results/pilot_local"
mkdir -p "$ROOT" "$HDD/outputs/local_huygens" "$HDD/outputs/local_gaussian"

echo "[local-hdd] huygens $(date -Iseconds)" | tee "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode huygens --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --h-mix-alpha 0.35 --physics-prob 0.7 --device cuda \
  --output-dir "$HDD/outputs/local_huygens" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-hdd] gaussian $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode gaussian --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --no-init-c2f --device cuda \
  --output-dir "$HDD/outputs/local_gaussian" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-hdd] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/eval_local_hdd.py" \
  --huygens "$HDD/outputs/local_huygens/best.pt" \
  --gaussian "$HDD/outputs/local_gaussian/best.pt" \
  --propose energy --device cuda --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-hdd] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
