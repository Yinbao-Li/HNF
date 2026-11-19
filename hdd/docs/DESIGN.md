# Huygens physical-degradation diffusion (local)

**HDD** = physical forward degradation with a Huygens propagator, learned reverse on a **local P window**.

## Forward

On a short window \(w\) around P:

\[
h \leftarrow (1-\alpha)\,h + \alpha\,\mathcal{H}(h),\quad
h \leftarrow h + \sigma_t\varepsilon
\]

with \(\mathcal{H}\) = frozen `HuygensWaveBlock` (init from c2f `shared.0`), small \(\alpha\), short \(T\).

Sensor noise is applied on the full trace before cropping: \(y = s + n\), then window \((s|_P,\, y|_P)\).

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
