# HDD pilot v1 — Huygens vs Gaussian (local)

Matched budget: 12 ep × 20k samples, T=8, STEAD. **Not TGRS.**

## Results

| Metric | Huygens | Gaussian |
|--------|--------:|---------:|
| Val / recon MSE (rand t) | 0.271 | **0.122** |
| Pick after degrade+reverse@T (ΔP vs clean) | −0.022 | **−0.005** |
| Heuristic denoise @ −5 dB (ΔP vs raw) | **−0.439** | −0.078 |

## Verdict

- **Reconstruction:** Gaussian wins under this schedule/architecture.
- **Real-noise heuristic denoise → pick:** both hurt; Huygens collapses picks — inference path is wrong or forward prior mismatches sensor noise.
- **Takeaway:** Physical-degradation idea still plausible, but current Markov-H + reverse net does **not** beat isotropic field noise; do not claim denoise/pick gains yet.

## Next (when continuing)

1. Freeze/pretrained Huygens from c2f; train reverse only.  
2. Proper inference for sensor noise (not encode-noisy→fake-t reverse).  
3. Or redefine degradation to mix \(\mathcal{H}\) with explicit noise-domain \(\sigma\) only on residual.
