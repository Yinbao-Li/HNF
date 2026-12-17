# Per-channel Huygens + spatial readout — EEG clinical protocol

**Status:** proposed (not yet run)
**Track:** returns to STEAD *picking* PNF architecture (temporal light cone within
one trace), **not** the graph deviation operator.

Companion tracks:
- graph α: `docs/huygens_deviation/HUYGENS_DEVIATION_EEG_PHASE2.md`
- frozen spatial probes: `docs/eeg/EEG_IMPACT_DISCOVERY.md`

---

## 1. Question

Does the **spatial distribution of per-electrode Huygens parameters** differ
between HC / AD / FTD?

The scientific object is a **19-dimensional parameter map**, obtained without
using diagnosis labels. Group comparison happens strictly after the front-end is
frozen.

---

## 2. Why not the graph

The graph track puts the physics into **inter-electrode geometric delay**
\(\tau_{ij}\approx r_{ij}/c\). On scalp EEG that prior is weak (Phase-2 v4).

Here the physics lives in the **within-trace causal Green kernel**
(`HuygensKernel.compute_causal_mask`, \(r \le c\,\Delta t\)), applied
independently per electrode. Spatial structure is then read out, not assumed.

---

## 3. Architecture

```
for each electrode c ∈ 1..19:
    x_c(t)  →  HuygensWaveBlock (shared weights)  →  θ_c  (per-channel params)

θ = [θ_1 … θ_19]   →  spatial readout  →  group comparison
```

Reused modules:

| Piece | Path |
|---|---|
| Green kernel + light cone | `hnf/kernel.py` (`HuygensKernel`) |
| Wave layers | `hnf/layers.py` (`HuygensWaveBlock`) |
| Reference per-channel + head model | `hnf/eeg_native_model.py` |
| Epoch loader / labels | `hnf/eeg_dataset.py` |
| Region masks | `hnf/eeg_geometry.py` (`REGION_CHANNELS`) |
| Band filter | `hnf/eeg_bandpass.py` |

**Weights are shared across electrodes.** Per-channel differences must come from
the signal, not from 19 independent parameter sets.

---

## 4. Per-channel readout \(\theta_c\)

Physical / self-supervised quantities only:

1. effective speed \(c_{\mathrm{eff}}\) (via `effective_wave_speed`)
2. envelope decay \(\gamma\)
3. \(\rho(t)\) summary statistics (mean / var / spectral centroid)
4. kernel deviation: reconstruction residual under the frozen kernel
5. light-cone occupancy: fraction of mass inside \(r \le c\,\Delta t\)

Explicitly **not** included: classifier logits, learned embeddings whose
supervision is the diagnosis label.

---

## 5. Training discipline (critical)

To avoid circularity, the front-end never sees diagnosis labels.

- **Objective:** self-supervised (masked reconstruction / next-step) only.
- **Fit set:** **HC subjects only**, subject-blocked.
- **Freeze:** after fitting, all kernel parameters are frozen.
- **Extract:** apply the frozen front-end to all 88 subjects.

This mirrors the residualizer discipline already required in
`docs/eeg/EEG_PROBE_PUBLISHABLE.md` (fit on train only; whole-sample fitting inflates
correlations).

---

## 6. Endpoints

Subject-level, after averaging epochs:

- per-region means of each \(\theta\) component (frontal / temporal / central / posterior)
- spatial gradient (frontal − posterior, left − right)
- full 19-vector distributional distance between groups

Contrasts: HC vs AD, HC vs FTD, AD vs FTD, with BH-FDR
(`hnf.eeg_clinical.benjamini_hochberg`).

---

## 7. Mandatory confound controls

The alpha-band graph run produced **all 16 region blocks significant in the same
direction**, which looks like a global scale shift rather than a spatial pattern.
The same trap applies per-channel.

1. **Band power covariate.** Regress out per-channel log band power
   (`welch_band_powers`) before group tests. An effect that vanishes is an
   amplitude effect, not a propagation effect.
2. **Global-shift check.** If every channel/region moves the same way, report it
   as a scalar offset, not a spatial pattern.
3. **Age / MMSE.** Available in `participants.tsv`; show incremental value.
4. **Healthy null.** LEMON has no patients — use it to confirm the readout is not
   simply tracking age.

---

## 8. Claim boundary

- Allowed: "spatial distribution of frozen per-channel Huygens parameters differs
  across diagnostic groups (exploratory)".
- Not allowed: \(\theta\) as conduction latency; clinical biomarker; cortical
  Huygens propagation as established mechanism.
- If the head is ever trained on labels, the result is a **classifier**, and must
  be reported as such.

---

## 9. Minimal first run

1. Self-supervised fit on HC only, broadband + alpha band.
2. Freeze; extract \(\theta\) for 88 subjects × 4 epochs.
3. Band-power-controlled group contrasts.
4. Compare against the graph-track alpha result as a sanity cross-check.
