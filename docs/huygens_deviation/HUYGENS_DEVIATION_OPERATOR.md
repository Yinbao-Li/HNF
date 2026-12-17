# Huygens / Wave prior — STEAD archive

**Active framework:** [`PROPAGATION_DYNAMICS_OPERATOR.md`](PROPAGATION_DYNAMICS_OPERATOR.md)  
This file documents the **wave/Huygens regime** used in STEAD Phase-1 (closed).

Wave is one \(K_{\mathrm{prior}}\) choice: \(K_{\mathrm{real}}=K_{\mathrm{prior}}\odot\alpha\).

## Claim

Complex spatiotemporal systems are represented as recursive **local secondary sources → Huygens propagation → local response → new sources**. Reality may deviate from the prior:

\[
K_{\mathrm{real}} = K_H \odot \alpha(x,t)
\]

The invertible scientific object is **α**, not a black-box waveform mapper. Forecast error is a **probe**, not the product.

## STEAD Phase-1 design

| Piece | Choice |
|--|--|
| Sample | One `source_id` with ≥5 stations |
| State \(X\) | Origin-aligned 3C envelope on a common grid `(N, T)` |
| Graph | Stations; edges use epicentral / interstation km |
| \(K_H\) | \(A_{ij}=r^{-1}e^{-\gamma r^2}\), lag \(\approx r/c\) |
| α | Encoded edge field `α_ij(t)` (static or dynamic) |
| Ablations | `fixed_kh` / `learnable_kernel` / `huygens_alpha` (+ persist, blackbox) |
| Artifacts | Per-event `alpha/*.npz` + heatmaps + counterfactual API |

Simulation is **not** the main result. Success = α **stable, repeatable, path-consistent, counterfactual-sensible**.

## Modules

```
hnf/huygens_deviation/
  stead_event_dataset.py   # multi-station STEAD loader
  prior_kernel.py          # K_H
  deviation_field.py       # α
  local_response.py
  rollout.py               # delayed message passing + CF
  losses.py
  baselines.py
  model.py
  eval_phys.py
  visualize.py
```

## Commands

```bash
cd HNF
PYTHONPATH=. python studies/huygens_deviation/run_stead_huygens_deviation_smoke.py

PYTHONPATH=. python studies/huygens_deviation/train_stead_huygens_deviation.py \
  --mode huygens_alpha --max-events 128 --epochs 20 \
  --output-dir outputs/huygens_deviation/stead_alpha

# Ablations
for m in fixed_kh learnable_kernel huygens_alpha; do
  PYTHONPATH=. python studies/huygens_deviation/train_stead_huygens_deviation.py \
    --mode $m --max-events 128 --epochs 20 \
    --output-dir outputs/huygens_deviation/ablation_$m
done
```

## Ablation history (STEAD Phase-1 — closed)

| ver | setting | outcome |
|--|--|--|
| v1–v4 | shared encoder | α ≈ fixed_kh / unstable; free kernel worse |
| v5c–v6 | per-event α + wave null | **PASS** (weak–moderate geometry sensitivity) |
| v6–v8 | TT as α meaning | **FAIL** (anti-align / OOS / hard-embed) |

Closed claim: **惠更斯先验有效 + 弱几何敏感 α**.

## EEG Phase-2 (independent, not transfer)

Same \(K_H\odot\alpha\) math; new loader `eeg_window_dataset.py`. Hypothesis: larger gap from geometric delay prior → more α room. Gates: vs α≡1, vs channel-shuffle null — **not** STEAD TT metrics.

```bash
PYTHONPATH=. python studies/huygens_deviation/run_eeg_huygens_deviation_smoke.py
PYTHONPATH=. python studies/huygens_deviation/run_eeg_huygens_deviation_event_invert.py \
  --max-epochs 128 --device cuda \
  --output-dir outputs/huygens_deviation/eeg_phase2_invert_v1
```
