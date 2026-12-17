# EEG evaluation protocol on ds004504 (and why the old numbers need requalifying)

This note records a measurement, not an opinion: the single 57/13/18 subject
split (`seed=42`) that all ds004504 model comparisons in this repository rest on
cannot resolve the differences it has been used to claim.

Reproduce with:

```bash
python studies/eeg/run_eeg_bandpower_baseline.py            # subject features + baseline
python studies/eeg/analyze_eeg_split_variance.py --n-reps 500
```

Outputs: `outputs/eeg/bandpower_baseline/`, `outputs/eeg/split_variance/`.

## 1. A band-power logistic regression beats every deep model on the canonical split

Features are per-channel log band power only: 19 electrodes x 4 bands
(delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 Hz) = 76 dimensions, averaged
over each subject's 10 s epochs. Classifier is L2 logistic regression.

3-class subject accuracy on the `seed=42` test set (n=18):

| model | subject acc |
|---|---:|
| **band power + logistic regression** | **0.833** |
| HNF native v3 | 0.778 |
| HNF Stage-1 | 0.778 |
| EEGNet | 0.722 |
| EEGNetv4 (Braindecode) | 0.722 |
| Shallow ConvNet | 0.667 |

The deep-model rows are pre-existing repository results
(`outputs/eeg/adftd_hnf_native_v3/`, `outputs/eeg/adftd_baseline_compare/`).

## 2. That split is the single most favourable one out of 500

Refitting the same band-power model over 500 random stratified subject splits of
the same shape (18 test subjects, all classes present):

| task | LOSO acc | split mean | split sd | 5th pct | 95th pct | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3-class | 0.568 | 0.544 | 0.100 | 0.389 | 0.722 | 0.167 | 0.833 |
| patient vs HC | 0.795 | 0.787 | 0.083 | 0.667 | 0.889 | 0.500 | 1.000 |
| AD vs FTD | 0.610 | 0.587 | 0.027 | 0.583 | 0.667 | 0.500 | 0.667 |

The 0.833 obtained on `seed=42` is the **maximum** of the 500-draw distribution,
and lies above the 95th percentile (0.722). The honest central estimate for this
feature set on 3-class is 0.544-0.568, not 0.833.

## 3. Resolution floor

One subject out of 18 is worth 0.056 accuracy. The split-to-split standard
deviation on the 3-class task is 0.100, about 1.8 subjects. Consequences:

- The HNF v3 (0.778) vs EEGNet (0.722) gap is **0.56 split-noise standard
  deviations**. It does not support a ranking.
- Any two models within roughly 0.20 accuracy of each other on this test set are
  indistinguishable at n=18.
- `outputs/eeg/valtest_pool_eval/` (n=31) is better but still selects
  checkpoints on the val split it then reports, so it is optimistically biased.

**Protocol going forward:** report leave-one-subject-out over all 88 subjects, or
repeated random splits with a standard deviation, and attach a Wilson 95%
interval to every accuracy. `studies/eeg/analyze_eeg_huygens_det_loso.py` does this by
default.

## 4. What the band-power result does and does not close

Patient vs HC is largely a spectral-amplitude question: LOSO AUC 0.812-0.795
from band power alone. This is consistent with the earlier negative closure in
`EEG_HUYGENS_CLINICAL_NEGATIVE.md`, where Huygens propagation group differences
vanished after regressing out per-subject log alpha power. A supervised detector
trained on patient-vs-HC labels can reach a good score by rediscovering this
shortcut, so that task cannot by itself demonstrate that propagation physics
contributes anything.

AD vs FTD is the opposite situation. Band power is at chance: LOSO accuracy
0.610 equals the majority-class rate exactly, LOSO AUC 0.459, and the split
distribution is tight (sd 0.027, max 0.667) so this is a genuine ceiling rather
than an untuned classifier. Spectral amplitude does not separate the two
dementias. This is the one contrast where a propagation model has room to supply
information that band power cannot, and it is where the Huygens detection
results should be read first.

Regularization was tuned by 5-fold CV over C in [0.003, 3.0] for each task, so
the bar is not a straw man: the 3-class optimum is C=0.1 (unchanged from the
untuned default) and patient-vs-HC improved only from 0.784 to 0.795.
