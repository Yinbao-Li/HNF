# Independent cohort replication protocol (Nature-sister P0)

**Primary discovery cohort:** OpenNeuro ds004504 (AD/FTD/HC)  
**Replication cohort:** MPI-LEMON (`external_data/eeg_lemon`)

## Pre-registered replication gates

| ID | Gate | Pass rule |
|--|--|--|
| R1 | instantaneous preferred vs wave | subject-boot Δ(mse_wave−mse_inst) CI>0 |
| R2 | α beats α≡1 (CF) | same as harden G1 |
| R3 | CF α on scrambled geometry | same as G4 |
| R4 | CF permute α edges | same as G6 |

**replication_pass** ≔ R2 ∧ R3 ∧ R4.  
R1 strengthens regime identity but is not required for α geometry-binding replication.

## Command

```bash
cd HNF
bash studies/eeg/launch_eeg_lemon_replication.sh
# monitor
tail -f logs/eeg_lemon_replication_v1.log
cat outputs/propagation_dynamics/eeg_lemon_replication_v1/AGGREGATE.md
```

## Paper figures

```bash
PYTHONPATH=. python studies/propagation_dynamics/plot_propagation_dynamics_paper_figures.py
# → docs/propagation_dynamics/figures/propagation_dynamics/fig1–fig4
```

## Claim update rule

- If LEMON `replication_pass=YES` → upgrade cover letter: *replicated on independent healthy cohort*.  
- If fail → keep Tier-2 on ds004504 only; discuss domain shift (clinical vs community EEG) honestly.
