# Huygens physical-degradation diffusion (local)

**HDD** = physical forward degradation with a Huygens propagator, learned reverse on a **local P window**.

## Forward

On a short window around P. Sensor noise first: \(y=s+n\), then crop.

**Markov (default):** \(h\leftarrow(1-\alpha)h+\alpha\mathcal{H}(h)+\sigma_k\varepsilon\)

**SDE (optional):** Euler–Maruyama of
\[
\mathrm{d}h=\alpha\big(\mathcal{H}(h)-h\big)\,\mathrm{d}t+\sigma(t)\,\mathrm{d}W
\]
with \(\Delta t=1/T\), noise scaled by \(\sqrt{\Delta t}\). \(\mathcal{H}\) frozen from c2f `shared.0`.

## Reverse + soft paste

Predict local \(\hat s|_P\) from the degraded field. Training and inference use

\[
\hat s_{\mathrm{soft}} = m\,\hat s|_P + (1-m)\,y|_P,\quad m\approx 0.35
\]

supervised / pasted against clean \(s|_P\). Window center at inference: frozen c2f coarse P.

## Gaussian ablation

Same pipeline with \(\mathcal{H}\) off (field noise only).

## Non-goals

- Full-trace diffusion as the main protocol  
- TGRS / `main.tex` edits until local metrics justify it  
