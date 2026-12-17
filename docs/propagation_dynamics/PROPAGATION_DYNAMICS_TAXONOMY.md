# Propagation Dynamics — taxonomy gates (case studies → classification framework)

**Goal:** Prove regime labels are cross-system *categories* under a fixed inventory
\(\mathcal{R}\) and decision rule \(\mathcal{I}\), not per-dataset refits.

## Inventory (closed)

`wave` | `instantaneous` | `diffusion` | `graph_diffusion`

## Gates

| ID | Test | Status |
|--|--|--|
| **T1** | Synthetic GT recovery (α≡1 probe, fixed \(\mathcal{I}\)) | **PASS** `synth_regime_ident_v1/` acc=1.0 |
| **T2** | Real-domain × prior score matrix (diagonal dominance) | pending (re-aggregate STEAD/EEG/SST) |
| **T3** | Family-locked transfer + cross-mismatch | pending |
| **T4** | Leave-one-domain fingerprint prediction | pending |

**Framework claim** requires T1∧T2∧T3 (T4 strengthens).

## T1 decision rule (locked)

Score each \(r\in\mathcal{R}\) by next-step MSE under **α≡1** (shared response fit under α≡1).  
\(\hat r=\arg\min_r \mathrm{MSE}_{\alpha\equiv1}(D,r)\).

α is *not* allowed to soak regime differences in the identifier.

## Artifact

- Code: `hnf/propagation_dynamics/synth_regime.py`, `studies/propagation_dynamics/run_synth_regime_identifiability.py`
- Result: `outputs/propagation_dynamics/synth_regime_ident_v1/AGGREGATE.md`
