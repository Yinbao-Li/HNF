# Huygens propagation and AD/FTD — negative closure

**Verdict:** under a Huygens prior, EEG propagation parameters show **no robust
HC / AD / FTD group differences**. Every apparent effect was an alpha-band
amplitude effect — including a supervised STEAD-style detection head trained
end-to-end on diagnosis labels (§4).

Cohort: OpenNeuro ds004504 (`external_data/eeg_adftd`), 88 subjects
(HC 29 / AD 36 / FTD 23), subject-level endpoints throughout.

---

## 1. What was tested

Two architectures, both with the light cone kept (no instantaneous prior).

| Track | Physics location | Scientific object |
|---|---|---|
| **Graph** | inter-electrode delay \(\tau_{ij}\approx r_{ij}/c\) | edge deviation \(\alpha_{ij}\), distance spectrum \((b_0,b_1,b_2)\) |
| **Per-channel** | within-trace causal Green kernel \(r \le c\,\Delta t\) | frozen per-electrode readout \(\theta_c\) |
| **Detection** | STEAD det path: \(\rho(t)\) → shared Huygens field → scalar head | supervised logits from wavefield energy (labels seen) |

Bands: broadband, delta, theta, alpha, beta.

---

## 2. Graph track — signal appears, then dissolves

Runner: `studies/eeg/run_eeg_huygens_clinical_group_probe.py`
Analysis: `studies/eeg/analyze_eeg_huygens_clinical_groups.py`,
`studies/eeg/analyze_eeg_huygens_regional_alpha.py`

### 2.1 Raw result looked strong

Alpha band, 4 epochs/subject × 3 seeds: **13/21** main contrasts and **32/48**
regional block contrasts passed FDR.

### 2.2 First warning sign

**All 16 region blocks moved in the same direction** (Δ between −0.12 and −0.20).
A genuine spatial pattern does not shift every block uniformly; a global scale
change does.

### 2.3 Band power explains it

`studies/eeg/analyze_eeg_huygens_power_confound.py` regresses out per-subject log band
power. Alpha power itself separates HC from AD (Δ = 0.18, \(p = 0.0099\)) —
reduced alpha is a well-known AD finding.

| feature | r(feature, power) | survives |
|---|---:|:---:|
| \(b_0\) | −0.787 | ✗ |
| `alpha_dev` | +0.710 | ✗ |
| `delta_vs_ones` | +0.722 | ✗ |
| \(b_2\) | −0.510 | ✗ |
| \(b_1\) | +0.151 | ✓ |

**3/18 survive.** Other bands: delta 0/18, theta 0/18, beta 1/18.

### 2.4 The one survivor did not replicate

\(b_1\) (distance slope) was the only amplitude-independent candidate, and it
strengthened under age control (HC vs AD FDR 0.021, HC vs FTD 0.045).

Replication at 12 epochs/subject (`..._alpha_v2`, 2 of 3 seeds, 2112 inversions):

| contrast | v1 (4 ep) | v2 (12 ep) |
|---|---:|---:|
| \(b_1\) HC vs AD | 0.021 | 0.060 |
| \(b_1\) HC vs FTD | 0.045 | 0.303 |

Critically, r(\(b_1\), power) rose **0.151 → 0.397**. Adding epochs made the
slope estimate *more* amplitude-dependent, not less — consistent with lower-SNR
epochs entering the pool. No feature survived in both versions.

---

## 3. Per-channel track — no signal at any stage

Front-end: `hnf/huygens_per_channel/`, runner
`studies/eeg/run_eeg_per_channel_huygens_probe.py`.

Design removes the amplitude channel by construction:

- input z-scored per electrode (front-end sees shape, not amplitude)
- weights shared across all 19 electrodes
- masked-reconstruction objective, **fit on HC subjects only**
- frozen before any patient data is touched; diagnosis labels never seen

Alpha band, 88 subjects, 36 θ features × 3 contrasts = 108 tests:

| run | ρ estimator | min raw FDR | survive |
|---|---|---:|---:|
| `..._alpha_v1` | pointwise MLP (collapsed) | 0.193 | 0/108 |
| `..._alpha_v2rho` | Conv1d, STEAD-style | 0.885 | 0/108 |

This is a stronger negative than the graph track: there was never a signal to
lose. Fixing ρ made it *more* null — the small residual differences in v1 were
compensation for a degenerate medium term.

### 3.1 The ρ collapse (worth remembering)

v1 estimated ρ with a **pointwise** MLP on a z-scored trace. Output was
essentially constant (across-epoch std 0.0007). Since ρ enters the kernel as
absorption \(\exp(-\bar\rho\,r)\), a constant ρ is a global scale that the
downstream LayerNorm removes — ρ carried no information at all.

The STEAD picking model does this correctly
(`hnf.picking_model.TemporalMediumDensity`): **Conv1d, kernel_size=7**, so ρ
reflects a local temporal neighbourhood. Porting that shape fixed it
(across-epoch std 0.0007 → 2.6; reconstruction MSE 0.685 → 0.610).

### 3.2 Learned ρ implies very short memory

With ρ free, the fit chose \(\rho \approx 45\). Absorption \(\exp(-\rho r)\)
then gives an effective memory of roughly **22 ms** — under a fifth of an alpha
cycle. The model suppressed long-range propagation on its own. Whatever the
front-end is doing, it is not long-range Huygens propagation.

---

## 3.3 How this differs from STEAD picking

| | STEAD picking | per-channel EEG |
|---|---|---|
| supervision | P/S arrival times (ground truth) | masked reconstruction, HC only |
| input | 3-component raw waveform | alpha-band envelope, **z-scored per channel** |
| rate / window | 100 Hz, 400 samples (≈4 s) | 128 Hz, 128 samples (1 s) |
| `local_window_sec` | 15.0 (≫ sequence, barely bites) | 0.25 (¼ of sequence) |
| wave speed | 6.0; separate learnable \(v_p\), \(v_s\) | fixed 1.0, single branch |
| depth | noise-cancel → ρ → shared field → P/S branches → pick heads | 2 wave blocks → linear decode |

**Light-cone caveat.** Both use `distance_mode="time"`, where \(r=\Delta t\).
The mask \(r \le c\,\Delta t\) then reads \(\Delta t \le c\,\Delta t\), which is
vacuous for \(c \ge 1\). In both tracks the operative constraints are causality
(\(\Delta t>0\)) and the window cutoff — the cone slope never binds. STEAD still
gets physics from \(c\) through the amplitude and phase terms
(\(e^{-\gamma r^2}\), \(e^{i\omega r}\)) with learnable \(v_p\), \(v_s\); the
EEG front-end, with fixed \(c=1\) and a single branch, gets almost nothing from
\(c\).

So the honest scope of the per-channel negative is: **a shallow,
amplitude-blind, short-window Huygens front-end carries no diagnostic group
information.** It does not rule out a deeper amplitude-aware variant — though
given §2, any signal such a variant found would need the same power control
before being believed.

---

## 4. Detection track — supervised STEAD det path, still no clinical signal

Model: `hnf/eeg_huygens_det.py` (`EEGHuygensDetModel`, `spatial_mode=trace`).
Runner: `studies/eeg/run_eeg_huygens_det_loso.py`. Scorer:
`studies/eeg/analyze_eeg_huygens_det_loso.py`.

This is the direct port the user asked for: **STEAD's detection branch only**
(no P/S picking, no arrival times). Nineteen electrodes are the "components"
of one trace; `TemporalMediumDensity` estimates \(\rho(t)\); two shared
`HuygensWaveBlock` layers propagate under a causal light cone; `ScalarDetHead`
reads mean wavefield energy → 3-class logits (HC / FTD / AD).

| setting | value |
|---|---|
| epoch | 10 s @ 128 Hz (1280 samples, full rate — no STEAD-style downsample) |
| light cone | `local_window_sec=2.5` → 319/1280 bins (25% of epoch, STEAD ratio) |
| training | 30 epochs/fold, AdamW, class-weighted CE |
| evaluation | **leave-one-subject-out**, 88 folds, ~27.5 h on GPU |
| baseline | per-channel log band power + logistic regression (`docs/eeg/EEG_EVALUATION_PROTOCOL.md`) |

### 4.1 LOSO accuracy (honest numbers)

| task | Huygens det | band power | majority |
|---|---:|---:|---:|
| 3-class | **0.545** [0.44, 0.65] | 0.568 | 0.409 |
| patient vs HC | **0.761** [0.66, 0.84] | 0.795 | 0.670 |
| AD vs FTD | **0.559** [0.43, 0.68] | 0.610 | 0.610 |

Macro-AUC: 3-class 0.712; patient vs HC 0.823; AD vs FTD 0.604.

Per-class recall (3-class): HC 0.655, **FTD 0.261**, AD 0.639. The model
systematically confuses FTD with AD (13/23 FTD subjects predicted AD).

### 4.2 Does Huygens add anything beyond band power?

Incremental test (5-fold CV on LOSO predictions): band power vs band power +
Huygens log-odds.

| task | Δ logloss | adds signal? | note |
|---|---:|:---:|---|
| 3-class | +0.044 | yes | acc still below band power alone (0.544 vs 0.523 LOSO-CV) |
| patient vs HC | +0.036 | yes | acc **worse** than band power alone (0.717 vs 0.786) |
| **AD vs FTD** | **−0.025** | **NO** | the only task where propagation could matter |

On the task with the most room (AD vs FTD — band power is at chance, LOSO AUC
0.459), the Huygens detector does not beat the spectral shortcut and does not
add incremental information once band power is in the model.

### 4.3 How this closes the STEAD-det question

The user's mapping was correct: STEAD det = "is there an event?", EEG det =
"is this a patient?". The port is technically faithful (same submodule chain,
rescaled time axis and channel count). The negative is therefore **not** due to
missing arrival-time labels — those were never on the det path.

What the result does show:

1. **Supervised end-to-end training does not rescue propagation.** Unlike the
   per-channel track (HC-only, no labels), this model sees diagnosis labels and
   still cannot beat a 76-dimensional band-power logistic regression on the
   tasks that matter.
2. **Patient vs HC is an amplitude problem.** Huygens det (0.761) is below
   band power (0.795). Any physics here is redundant with spectral power.
3. **AD vs FTD remains unresolved but not by Huygens.** Accuracy is below the
   majority-class rate; AUC 0.604 is only marginally above chance. This is
   consistent with §2–§3: nothing in the Huygens-only family separates the two
   dementias on resting-state ds004504.

Artifacts: `outputs/eeg/huygens_det_loso_trace/` (`folds.jsonl`,
`loso_results.json`, `LOSO_REPORT.md`).

---

## 5. Conclusion

The graph-track effect was amplitude. When an architecture blocks the amplitude
path by design, propagation parameters carry no diagnostic group information.
A supervised STEAD-style detection head — the most direct "event vs noise →
patient vs HC" mapping — still does not beat band power and adds nothing for
AD vs FTD.

Claims that are **not** supported:

- Huygens α as an AD/FTD biomarker
- cortical Huygens propagation differing by diagnosis
- α or θ as conduction latency
- STEAD-style Huygens detection as a clinical classifier on resting-state EEG

---

## 6. Methodological transferables

1. **Uniform-direction blocks ⇒ suspect a scalar offset.** If every region moves
   together, it is a global shift, not a spatial pattern.
2. **Always regress out band power** for any envelope-derived quantity on
   clinical EEG. Diagnostic groups differ in band power before any model runs.
3. **Slope-like quantities are safer than intercept-like ones**, but verify —
   \(b_1\)'s power coupling more than doubled with sample size.
4. **More epochs is not more evidence** when the added epochs are lower SNR.
5. **Age control can strengthen an effect**; it is not only a deflator.
6. **Check that learned latents actually vary.** A pointwise estimator on
   normalized input collapses to a constant, and a constant absorption term is
   erased by the next LayerNorm. Log the across-sample std of every latent you
   claim to have learned.
7. **`distance_mode="time"` makes the light cone vacuous for \(c \ge 1\).**
   The cone slope only binds in `feature` / `hybrid` mode, or with \(c<1\).
8. **Single hold-out splits cannot rank models on ds004504.** A band-power
   baseline scores 0.833 on the canonical `seed=42` test set but only 0.568
   LOSO; the gap is 0.56 split-noise standard deviations
   (`studies/eeg/analyze_eeg_split_variance.py`). Use LOSO or repeated splits.

---

## 7. Artifacts

| Path | Content |
|---|---|
| `outputs/huygens_deviation/eeg_huygens_clinical_probe_v1` | broadband graph α |
| `outputs/huygens_deviation/eeg_huygens_clinical_probe_{delta,theta,alpha,beta}_v1` | per-band graph α |
| `outputs/huygens_deviation/eeg_huygens_clinical_probe_alpha_v2` | 12 epochs/subject replication (2 seeds) |
| `outputs/huygens_per_channel/eeg_per_channel_alpha_v1` | frozen per-channel θ (collapsed ρ) |
| `outputs/huygens_per_channel/eeg_per_channel_alpha_v2rho` | frozen per-channel θ (Conv1d ρ) |
| `outputs/eeg/bandpower_baseline/` | per-channel log band-power features + baseline |
| `outputs/eeg/split_variance/` | n=18 split noise floor |
| `outputs/eeg/huygens_det_loso_trace/` | STEAD det path, 88-fold LOSO |
| `docs/eeg/EEG_PER_CHANNEL_HUYGENS_PROTOCOL.md` | per-channel design |
| `docs/eeg/EEG_EVALUATION_PROTOCOL.md` | why hold-out rankings fail |
