# HDD — Huygens physical-Degradation Diffusion

Local physical-degradation diffusion around P for waveform recovery / pick support.

## Idea

- Observation: STEAD event + real noise  
- Crop a short window around P (~4 s)  
- Forward: optional weak residual \(\mathcal{H}\) (frozen from c2f) + light field noise  
- Reverse → clean local window; paste back into the full trace  

## Layout

```
hdd/
  huygens_degradation.py   # encode / residual-H / reverse
  local_window.py          # crop / paste / peak centers
  sensor_noise.py          # STEAD noise mix
  tools/train_local_hdd.py
  tools/eval_local_hdd.py
  scripts/hdd_pilot_local.sh
  docs/DESIGN.md
```

## Run

```bash
cd /path/to/TRELLIS/HNF
bash hdd/scripts/hdd_pilot_local.sh
```

Do **not** push unless asked. Not part of TGRS.
