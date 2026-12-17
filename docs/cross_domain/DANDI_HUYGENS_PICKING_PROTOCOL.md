# DANDI:000458 Huygens picking protocol

**Why pivot here:** ds004504 resting-state EEG has no event onsets. Under a
Huygens-only prior, graph / per-channel / detection tracks all closed negative
(`docs/eeg/EEG_HUYGENS_CLINICAL_NEGATIVE.md`). DANDI:000458 provides **known
cortical electrical stimulation** with trial-level onset times — the setting
where STEAD-style picking is scientifically legitimate.

## Scientific mapping

| STEAD (seismic) | DANDI:000458 (EEG) |
|---|---|
| P-phase arrival | **Electrical stim onset** (ground truth in NWB) |
| S-phase arrival | *none* (S loss weight = 0) |
| event vs noise | all trials are stim events (`det=1`) |
| 3-component trace | **30-channel surface EEG** |
| catalog distance | electrode XYZ (optional geometry) |
| train/val/test split | **leave-one-animal-out (LOAO)** |

This is **not** a clinical classifier. The question is whether the Huygens
backbone can **pick a known propagation event** and whether readable θ differs
by brain state (awake / anesthesia / recovery) — a hypothesis, not pre-claimed.

## Data pipeline

```bash
# 1. Download NWB (8 sessions, ~GB each — run locally)
python studies/cross_domain/download_dandi_000458.py --max-assets 0

# 2. Build trial panel (stim snippets + LOAO splits)
python studies/cross_domain/build_dandi458_trial_panel.py \
  --data-dir data/dandi/000458 \
  --output-dir outputs/nmi_track/dandi458_panel \
  --pre-sec 0.05 --post-sec 0.5

# 3. Train Huygens picking (LOAO)
python studies/cross_domain/train_dandi_huygens_picking.py \
  --panel-dir outputs/nmi_track/dandi458_panel \
  --output-dir outputs/nmi_track/dandi458_picking \
  --device cuda --epochs 40
```

Without NWB files, step 3 falls back to a **synthetic toy panel** for smoke
tests (`hnf/dandi_picking_dataset.py`).

### Trial window

- Default: 50 ms pre-stim + 500 ms post-stim
- Sampling rate: from NWB (typically ~500 Hz → ~275 samples)
- Onset index: `round(pre_sec × rate)` after optional resampling
- Per-snippet z-score (already in panel builder)

### Light cone

STEAD uses `local_window_sec=15` on a 60 s trace (25% of epoch). For DANDI we
use the same ratio:

```
local_window_sec = 0.25 × (pre_sec + post_sec) ≈ 0.14 s
```

Time axis: `t = linspace(0, epoch_sec, seq_len)` — **not** STEAD's hardcoded 60 s.

## Model

Full `STEADHNFPickingModel` (`hnf/picking_model.py`):

```
x (T, 30) → TemporalMediumDensity → ρ(t)
         → ComponentSecondarySources → shared HuygensWaveBlocks
         → P branch → stim-onset pick curve
```

Loss: weighted P pick BCE + small det BCE; **S pick weight = 0**.

## Evaluation (LOAO)

Per held-out animal:

| metric | definition |
|---|---|
| `onset_mae_sec` | \|argmax(p̂) − onset\| in seconds |
| `onset_hit_rate` | fraction within tolerance (default 10 ms) |
| `p_f1` | STEAD pick F1 at threshold 0.3 |

Aggregate: mean over animals. Compare to:

- naive onset-at-`pre_sec` (MAE = 0 by construction — sanity only)
- amplitude-only onset (max derivative / peak) baseline *(TODO)*

## Relation to existing Domain II scaffold

`studies/cross_domain/run_dandi458_sparse_recon_scaffold.py` fits `StimGreenProbe` for **sparse
surface reconstruction** (Fig 4). The picking track here is complementary:

| scaffold | picking track |
|---|---|
| inverse Green θ on electrode graph | forward STEAD backbone + pick head |
| held-out channel reconstruction | **temporal onset** accuracy |
| diffusion / damped_wave / hybrid | huygens / huygens_fresnel |

Both share the same trial panel; do not merge losses.

## Success criteria (pre-registered)

1. **Pick sanity:** mean LOAO onset MAE < 20 ms and hit rate > 0.7 on real NWB.
2. **Beat trivial:** outperform max-derivative baseline on held-out animals.
3. **State hypothesis (optional):** if θ(readable) clusters by
   awake/anesthesia/recovery with LOAO-valid inference, report as exploratory.

Failure on (1) means Huygens picking does not transfer to evoked EEG either —
close the STEAD→EEG line entirely.

## Artifacts

| path | content |
|---|---|
| `data/dandi/000458/` | NWB files + MANIFEST |
| `outputs/nmi_track/dandi458_panel/` | trials.csv, snippets/, SUMMARY.json |
| `outputs/nmi_track/dandi458_picking/` | loao_folds.jsonl, SUMMARY.json |
| `hnf/dandi_picking_dataset.py` | dataset |
| `studies/cross_domain/train_dandi_huygens_picking.py` | LOAO trainer |
