#!/usr/bin/env bash
# Local HDD with SDE Euler–Maruyama forward; eval c2f + soft paste.
set -euo pipefail
HNF="$(cd "$(dirname "$0")/../../.." && pwd)"
HDD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HNF"
EP="${EP:-12}"
SPE="${SPE:-20000}"
BS="${BS:-16}"
ROOT="$HDD/results/pilot_local_sde"
mkdir -p "$ROOT" "$HDD/outputs/local_sde_huygens" "$HDD/outputs/local_sde_gaussian"

echo "[local-sde] huygens $(date -Iseconds)" | tee "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode huygens --forward-style sde --train-mix 1.0 \
  --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --h-mix-alpha 0.35 --physics-prob 0.7 --device cuda \
  --output-dir "$HDD/outputs/local_sde_huygens" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-sde] gaussian $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/train_local_hdd.py" \
  --mode gaussian --forward-style sde --train-mix 1.0 --no-init-c2f \
  --epochs "$EP" --samples-per-epoch "$SPE" --batch-size "$BS" \
  --win-sec 4 --device cuda \
  --output-dir "$HDD/outputs/local_sde_gaussian" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-sde] eval $(date -Iseconds)" | tee -a "$ROOT/run.log"
python -u "$HDD/tools/eval_local_hdd.py" \
  --huygens "$HDD/outputs/local_sde_huygens/best.pt" \
  --gaussian "$HDD/outputs/local_sde_gaussian/best.pt" \
  --propose c2f --paste soft --mix 0.35 --device cuda \
  --output-dir "$ROOT" \
  2>&1 | tee -a "$ROOT/run.log"

echo "[local-sde] done $(date -Iseconds)" | tee -a "$ROOT/run.log"
