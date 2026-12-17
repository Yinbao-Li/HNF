# EEG track under Propagation Dynamics (was “Huygens Phase-2”)

**Framework:** `docs/propagation_dynamics/PROPAGATION_DYNAMICS_OPERATOR.md`  
Huygens is **one candidate regime**, not the EEG assumption.

## Why the upgrade

EEG Phase-2 v4 (distance α, shared response, multi-step):

- vs α≡1 / geometry null: weak PASS (~+2% rel geom)  
- **lag=0 ablation: delayed wave prior much worse than instantaneous coupling**

→ Do not force delayed Huygens on scalp EEG. Run fair **prior regime ablation**.

## Active experiment

```bash
cd HNF
PYTHONPATH=. python studies/eeg/run_eeg_propagation_regime_ablation.py \
  --max-epochs 128 --seeds 42,43,44 --device cuda \
  --output-dir outputs/propagation_dynamics/eeg_regime_ablation_v1
```

Priors (matched budget): `instantaneous` | `graph_diffusion` | `diffusion` | `wave`

Ranking key: geometry-null subject CI + rel_geom, then probe MSE.  
Outputs: α, prior amp/lag, AGGREGATE ranking.

## Archival Huygens-only EEG runs

| ver | note |
|--|--|
| v1–v3 | free/distance α under Huygens \(K_H\) |
| v4 | shared resp + lag0 → motivated regime framework |

Artifacts under `outputs/huygens_deviation/eeg_phase2_invert_v*`.

## Clinical group question — closed negative

A Huygens-only clinical probe (full 88-subject AHEPA cohort, 4 bands, graph α
plus a frozen per-channel front-end) found **no robust HC / AD / FTD
differences**: the apparent alpha-band effect was band-power amplitude, and the
one amplitude-independent candidate (\(b_1\)) failed to replicate at higher
epoch counts.

See `docs/eeg/EEG_HUYGENS_CLINICAL_NEGATIVE.md`.
