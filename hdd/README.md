# HDD — Huygens physical-Degradation Diffusion

**New paper track** (not IEEE TGRS / not `paper/tgrs`).

**Objective (v2):** GT = STEAD event \(s\); obs \(y=s+\) STEAD noise; physical forward on \(y\), reverse \(\rightarrow\hat s\).

## Layout

```
hdd/
  README.md                 # this file
  huygens_degradation.py    # core module (import: hdd.huygens_degradation)
  docs/DESIGN.md            # method design
  tools/                    # train + eval
  scripts/                  # pilot compare shell
  results/                  # smoke + pilot_v1 metrics
  outputs/                  # local checkpoints (gitignored if desired)
```

Shared STEAD loaders / c2f picker still live under the parent HNF repo (`hnf/`, `tools/`, `outputs/stead_c2f_imp_RSP/`).

## Quick start

```bash
cd /path/to/TRELLIS/HNF
python hdd/tools/train_huygens_degradation_diffusion.py --device cuda --epochs 2
# matched Huygens vs Gaussian pilot:
bash hdd/scripts/hdd_pilot_compare.sh
```

## Status

- pilot_v1/v2: full Markov H was too destructive; Huygens hurt picks.
- **pilot_v3:** freeze c2f Huygens, residual mix α; sensor denoise — Gaussian still edged out.
- **pilot_v4:** hard physics (reverb/response/emergent/2nd event)+noise. `bash hdd/scripts/hdd_pilot_hard_physics.sh`
- Do **not** push to remote unless asked; TGRS `main.tex` untouched.
