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
# inference-only protocol sweep on existing ckpts:
python hdd/tools/eval_local_hdd.py --huygens hdd/outputs/local_huygens/best.pt \
  --gaussian hdd/outputs/local_gaussian/best.pt --grid --output-dir hdd/results/pilot_local_infer
```

Preferred protocol: train with `--train-mix 0.35`; infer with **c2f coarse P + soft paste**.  
`bash hdd/scripts/hdd_pilot_local_soft.sh`

Do **not** push unless asked. Not part of TGRS.
