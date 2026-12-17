# NMI Dual-Domain Roadmap (locked — no retreat)

**Thesis:** When data are scarce and SNR is poor but causal physics is strong,
PNF recovers *physics-indexed readable quantities* that black-box and soft-penalty
models cannot. Keywords: **small-n × hard prior × readable θ**.

**Interpretability moat (locked):** upgrade kernel θ into a **physical causal graph**
(causal structure = known physics; weights = intervenable θ; residuals = unknown-physics
*candidates*). Attention is allowed **only** as discrete known-path selection—not
token weighting, not “causal attention.” Proof = intervene / predict / verify.
Full protocol: `docs/propagation_dynamics/PNF_PHYSICAL_CAUSAL_GRAPH.md`.

**Prior closure (locked — methodological, not polish):** Hard priors are power *and*
blind spot. Close reviewer knives on (1) form arbitrariness, (2) |\theta| selection,
(3) new physics vs Ansatz misspecification via form-robustness sweep +
identifiability/IC + residual classifier gate.
Protocol: `docs/propagation_dynamics/PNF_PRIOR_CLOSURE.md`. Unclassified leftovers are **not** discoveries.

**Venue target:** Nature Machine Intelligence / Nature Computational Science.

**Domains (only two in main text):**
1. **Domain I — STEAD:** scale reliability + **sample-efficiency learning curves** + kernel ablation/invertibility.
2. **Domain II — DANDI:000458:** known cortical stimulation → sparse surface EEG → hidden field (held-out electrodes + Neuropixels LFP/spikes) + state-dependent θ (awake/anesthesia/recovery) as *hypothesis*, not pre-claimed.

**Demoted:**
- AHEPA leftover–MMSE: remove from main claims (SI exploratory transfer only, or delete).
- Rheology tube–MWD: Extended Data / SI memory-kernel illustration only.
- SoCal “PNF-unique discovery”: already falsified; keep only as classical-coda reproducibility note under Domain I readability.

---

## Non-negotiable deliverables

### Fig 2 — Learning curves (reviewer knife #1)
| Item | Spec |
|------|------|
| n grid | **50, 200, 1000, 10000** (+ optional 30k) |
| Models | PNF (run28 family), PhaseNet, EQTransformer, capacity-matched unconstrained CNN/MLP if available |
| Metrics | detection/pick F1 + MAE **and** readable-proxy (ρ peak fidelity / kernel recoverability on synth paired eval) |
| Seeds | ≥3 |
| Success | At n≤200, PNF beats black-box on task **or** (preferred) recovers readable physics while black-box has none |

Entry: `studies/propagation_dynamics/run_nmi_learning_curve_matrix.py` → `bash outputs/nmi_track/run_learning_curves.sh`

### Fig 3 — Invertibility + prior closure (= causal-graph **B** + Principles I–III)
| Item | Spec |
|------|------|
| Wave | recover (γ, ω, c) vs n_obs, noise, n_starts |
| Diffusion | recover D eigenvalues / anisotropy (existing EEG synth) |
| Ablation | Green vs unconstrained / random / **wrong-physics** kernel |
| Multi-start | ≥8 random inits; report success fraction + param CV |
| Intervention | `do(θ)` → predict Δresponse; score vs held-out / synth GT (not weight size) |
| **I Form sweep** | neighbor envelopes/carriers; conclusions stable or sensitivity reported |
| **II \|\theta\|** | nested models + AIC/BIC/holdout + collinearity; rheology K not frozen |
| **III Residual gate** | classify r → {noise, Ansatz mismatch, novelty candidate}; (c) needs structure∧robust∧predict |
| Optional A | discrete path router over known Green/classical paths only (SI if needed) |
| C language | only gate-(c); SoCal uniqueness already failed |

Entries:
- `studies/propagation_dynamics/run_nmi_synth_invertibility_suite.py` (principle wrong-physics — necessary, not sufficient)
- `docs/propagation_dynamics/PNF_PRIOR_CLOSURE.md` (required tools to add: form sweep, θ selection, residual gate)

### Fig 4–5 — DANDI:000458
| Item | Spec |
|------|------|
| Split | **leave-one-animal-out** (never random trial mix across animals) |
| Sparse rates | 10% / 25% / 50% electrodes + contiguous masks |
| Targets | held-out surface EEG; depth LFP; spike-rate evoked |
| Baselines | kriging/spline, GNN/FNO/unconstrained kernel when available |
| States | awake / isoflurane / recovery (hypothesis for Δθ) |
| Kernels v1 | diffusion-only, damped-wave, hybrid (compare; do not over-parameterize) |

Entries:
- `studies/cross_domain/download_dandi_000458.py`
- `studies/cross_domain/build_dandi458_trial_panel.py`
- `hnf/stim_neural_field.py`
- `studies/cross_domain/run_dandi458_sparse_recon_scaffold.py`

### Manuscript
`scripts/sn-article-nmi.tex` — dual-domain NMI article (this is the new primary draft).

---

## Execution order
1. Emit + (GPU) run learning curves.
2. Run synth invertibility suite on CPU/GPU.
3. Download DANDI subset → trial panel → sparse-recon scaffold → LOAO experiments.
4. Only then freeze abstract/figures for submission.

## Honesty clause
Null on anesthesia Δθ is acceptable if Fig 4 reconstruction holds.
Do **not** inflate AHEPA or SoCal uniqueness to fill the story.
