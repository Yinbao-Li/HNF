# Propagation Dynamics — graded claims for publication

**Date:** 2026-08-21  
**Framework:** `PROPAGATION_DYNAMICS_OPERATOR.md`  
**Rule:** Claim strength ≤ evidence. Do not sell MSE as mechanism.

---

## Tier 0 — Methods (always OK)

Complex systems are modeled as recursive local propagation:

local state → local response → neighborhood propagation (\(K_{\mathrm{prior}}\)) → secondary sources.

Reality is \(K_{\mathrm{real}}=K_{\mathrm{prior}}\odot\alpha\). Forecast is a probe.

Regimes compared under matched budget: **wave**, **instantaneous**, **diffusion**, **graph_diffusion**.

---

## Tier 1 — Domain regime identity (current best evidence)

| Domain | Preferred \(K_{\mathrm{prior}}\) | Evidence |
|--|--|--|
| STEAD seismology | **wave / Huygens** (finite lag) | Phase-1 closed: wave prior ≫ free adjacency; weak geometry-sensitive α; TT residual claim falsified |
| Scalp EEG (ds004504) | **instantaneous** (lag≡0) | Regime ablation merged: inst mse≈0.064, rel_geom≈+15%; graph_diffusion second; wave worse |
| NOAA SST (sensors) | **graph_diffusion** (diffusion family) | `sst_regime_ablation_v1`: preferred=`graph_diffusion`, rel_geom≈0.76; `diffusion_family_preferred=YES` |

**Paper sentence (Tier 1):**  
*Local propagation dynamics admit identifiable regimes: delayed wave-like priors suit multi-station seismic envelopes; scalp EEG prefers instantaneous geometric coupling over delayed Huygens; NOAA SST sensor networks prefer a graph-diffusion prior over wave or instantaneous coupling.*

---

## Tier 1.5 — Regime taxonomy (cross-system identifiability)

Protocol: `docs/propagation_dynamics/PROPAGATION_DYNAMICS_TAXONOMY.md`.

| gate | status |
|--|--|
| **T1** synth GT recovery | **PASS** (`synth_regime_ident_v1/`, acc=1.0, 4×4 diagonal) |
| T2 real-domain score matrix | pending |
| T3 family-locked transfer | pending |
| T4 leave-one-domain fingerprint | pending |

**Paper sentence (T1 only):**  
*Under a fixed regime inventory and an α≡1 decision rule, synthetic systems with known ground-truth propagators are recovered with perfect confusion-matrix accuracy — establishing that regime identity is identifiable in principle, not merely a per-dataset fit label.*

---

## Tier 1.75 — Unified physical computational primitive (ACTIVE)

Protocol: `docs/propagation_dynamics/UNIFIED_PHYSICAL_COMPUTATIONAL_PRIMITIVE.md`.  
Code: `hnf/propagation_dynamics/unified/`.

| gate | status |
|--|--|
| Unified interface \(P(X;G,\Theta,\alpha)\) | **landed** |
| Special-case recovery of legacy priors (`exact` backend) | **PASS** (`unified_special_case_v1/`; exact+unified corners) |
| Continuous \(\Theta\) paths (wave↔instant↔diffusion) | **PASS** (`unified_continuum_v1/`; `all_paths_continuous_enough=YES`) |
| Real-domain Θ* empirical instances (α≡1 probe) | **PASS** (`unified_empirical_instances_v1/` SST/EEG; `unified_stead_regime_ablation_v1/` STEAD→wave; exact↔unified preferred parity) |
| Continuous dynamical space \(\Theta(\lambda)\) wave→damped-wave→diffusion | **PASS** (`unified_theta_lambda_v1/`; primary `dynamical_space_pass=YES`, `visits_damped_wave=YES`) |
| Multi-primitive mixture \(\sum_k\alpha_k K_k\) | **PAUSED** |

**Paper sentence (Tier 1.75):**  
*Wave, instantaneous, and graph-diffusion operators are recoverable as named corners of one continuous mechanism-coordinate family \(P(X;G,\Theta)\). On real SST, EEG and STEAD windows, α≡1 probes under that family recover the Tier-1 preferred regimes (SST: graph_diffusion; EEG: instantaneous; STEAD: wave), with exact and unified backends in preferred-label parity.*

**Paper sentence (continuous dynamical space):**  
*A telegrapher-inspired path \(\Theta(\lambda)\) connects wave (\(\lambda=0\)) to diffusion (\(\lambda=1\)) with monotone lag collapse and an intermediate damped-wave phase (peak travel-time damping at mid-\(\lambda\)), supporting the stronger claim that regimes form a continuous dynamical space rather than only a discrete dictionary of operators.*

---

## Tier 2 — α geometry-bound under preferred regime (EEG strongest)

Hardening artifact: `outputs/propagation_dynamics/eeg_instantaneous_harden_v1/`  
**paper_ready_mechanism=YES**, **paper_ready_strong=YES** (5 seeds, subject bootstrap).

| gate | result | notes |
|--|--|--|
| G1 α vs α≡1 | PASS | large CF gap |
| G2 channel-shuffle | PASS | smaller Δ but CI>0 |
| G3 geom-scramble refit | PASS | |
| G4 CF α on wrong geom | PASS | rel≈**+82%** |
| G6 CF permute α | PASS | rel≈**+64%** |
| G7 b1 sign stability | PASS | agree=1.0 across seeds |

**Paper sentence (Tier 2 / 2S):**  
*Under the EEG-preferred instantaneous prior, a low-dimensional distance-structured deviation α is necessary for multi-electrode envelope prediction and is bound to electrode geometry under counterfactual interventions (wrong geometry; edge permutation), with seed-stable distance slope.*

---

## Tier 2.5 — α → hypothesis → reinjection (Phase B)

Protocol: `docs/propagation_dynamics/PROPAGATION_DYNAMICS_ALPHA_CLOSURE.md`.

| item | status |
|--|--|
| SST H1 RDG on `graph_diffusion` | **`closure_pass=YES`** (H1c′, ℓ=0.5; `sst_alpha_rdg_closure_v3/`) |
| SST RDG physics map | **`physics_consistency_pass=YES`** (`sst_rdg_physics_v1/`) — near boost / mid cut vs contrast; scale=sensor-graph (not Rd) |
| EEG RDG on `instantaneous` | **Graded: Partial–Weak** (v1): ≈23% windows near-full (rel≤5%), ≈46% moderate (rel≤20%), wrong>named≈73%; **no** ones-gap absorption; not SST-level full closure. See `eeg_alpha_rdg_closure_v1/GRADED_CLOSURE.md` |
| Claim upgrade | Cross-regime **full** Tier 2.5 **no**; allowed: SST full RDG closure + EEG **partial** RDG transfer (contrast) |

**Paper sentence (Tier 2.5, contrast):**  
*On NOAA SST under graph-diffusion, a range-dependent gain mined from α freezes on held-out seeds, fails under sign flip, and aligns with SST-contrast geometry. On scalp EEG under an instantaneous prior, the same RDG family only partially tracks free-α (about one-fifth of windows near-full; about half moderate) and does not absorb the α≡1 gap on average — establishing regime-dependent closure depth rather than a universal α→RDG law.*

---

## Tier 3 — Not claimed (unless new evidence)

- α as clinical AD/FTD biomarker  
- Universal Huygens principle across cortex and Earth  
- α as classical seismic tomography / travel-time residual map  
- Black-box SOTA forecasting as the scientific product  

---

## Next for Nature-sister packaging

1. ~~Independent LEMON replication~~ **DONE (PASS)**  
2. **External baselines** (running): `studies/eeg/run_eeg_baseline_ablation.py`  
3. Manuscript Results skeleton + cover letter using Tier1+2 + replication  
4. Optional exploratory clinical α appendix only

| Artifact | Role |
|--|--|
| `outputs/huygens_deviation/event_invert_v6/` + Phase-1 conclusions | STEAD wave regime + weak α |
| `outputs/propagation_dynamics/eeg_regime_ablation_merged/` | EEG regime ranking |
| `outputs/propagation_dynamics/eeg_instantaneous_harden_v1/` | Tier-2 gates **YES / strong** |
| `outputs/propagation_dynamics/eeg_lemon_replication_v1/` | **Independent LEMON replication PASS** (R1–R4) |
| `docs/propagation_dynamics/figures/propagation_dynamics/` | Paper figs 1–4 |

### Replication snapshot (LEMON)

- instantaneous mse 0.076 vs wave 0.098 (**R1 PASS**)  
- CF wrong-geom rel ≈ **+67%** (CI [0.37, 1.09], 90 subjects)  
- `replication_pass=YES`

## Next for Nature-sister packaging

1. ~~Independent LEMON replication~~ **DONE (PASS)**  
2. **External baselines** (`eeg_baseline_ablation_v1` + `eeg_baseline_cf_pareto_v1`): **DONE — mixed**  
   - MSE: local/free beat ours; ours beats inst_ones/uniform/wave  
   - Unfair weight-permutation “geom CF” also hits free_adj → `mechanism_advantage=NO` under that metric  
   - **Fair follow-up running:** `eeg_dist_only_cf` (scramble distances only; free/local must be insensitive)  
3. ~~SST Domain III~~ **DONE** — preferred=`graph_diffusion`, diffusion_family=YES  
4. ~~Phase B H1~~ **DONE** — SST RDG `closure_pass=YES` (H1c′)  
5. Optional: EEG RDG closure (same protocol)  
6. Manuscript Results skeleton + cover letter (Tier1+2+2.5 + LEMON + dist-only CF + SST)  
7. Optional exploratory clinical α appendix only  

---

## Reviewer-facing honesty paragraph (use as-is)

We do not assume a single physical propagator for all domains. Instead we treat Huygens/wave, diffusion, and instantaneous coupling as regimes of one local-propagation skeleton, identify the preferred regime by matched-budget ablation with geometry controls, and invert a multiplicative deviation α relative to that prior. On STEAD, delayed wave priors are favored; on scalp EEG, instantaneous geometric coupling is favored and delayed Huygens is disfavored. Claims about α as a geometry-bound deviation field are gated by counterfactual tests (wrong geometry, edge permutation), not by forecast MSE alone.
