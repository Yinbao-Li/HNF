#!/usr/bin/env bash
# HDD local soft-paste track: train mix*hat+(1-mix)*y ≈ s; eval c2f+soft.
set -euo pipefail
HNF="$(cd "$(dirname "$0")/../../.." && pwd)"
HDD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HNF"
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-16}"
MIX="${MIX:-0.35}"
ROOT="$HDD/results/pilot_local_soft"
mkdir -p "$ROOT" "$HDD/outputs/local_soft_huygens" "$HDD/outputs/local_soft_gaussian"

echo "[local-soft] huygens $(date -Iseconds)" | tee "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode huygens --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --train-mix "$MIX" --h-mix-alpha 0.35 --physics-prob 0.7 --device cuda \
  --output-dir "$HDD/outputs/local_soft_huygens" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-soft] gaussian $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode gaussian --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --train-mix "$MIX" --no-init-c2f --device cuda \
  --output-dir "$HDD/outputs/local_soft_gaussian" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-soft] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/eval_local_hdd.py" \
  --huygens "$HDD/outputs/local_soft_huygens/best.pt" \
  --gaussian "$HDD/outputs/local_soft_gaussian/best.pt" \
  --propose c2f --paste soft --mix "$MIX" --device cuda \
  --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-soft] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
