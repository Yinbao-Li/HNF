# HDD — Huygens physical-Degradation Diffusion

Local physical-degradation diffusion around P for waveform recovery / pick support.

## Idea

- Observation: STEAD event + real noise  
- Crop a short window around P (~4 s)  
- Forward: optional weak residual \(\mathcal{H}\) (frozen from c2f) + light field noise  
- Reverse → clean local window; paste back into the full trace  

## Layout

```
studies/hdd/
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
bash studies/hdd/scripts/hdd_pilot_local.sh
# inference-only protocol sweep on existing ckpts:
python studies/hdd/tools/eval_local_hdd.py --huygens studies/hdd/outputs/local_huygens/best.pt \
  --gaussian studies/hdd/outputs/local_gaussian/best.pt --grid --output-dir studies/hdd/results/pilot_local_infer
```

Preferred protocol: train with `--train-mix 0.35`; infer with **c2f coarse P + soft paste**.  
`bash studies/hdd/scripts/hdd_pilot_local_soft.sh`

Exploratory study; not part of any submitted paper.
