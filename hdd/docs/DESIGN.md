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

## Reverse

Predict clean local waveform \(\hat s|_P\) from the degraded local field. Paste back with edge blend; evaluate with frozen c2f picks.

## Gaussian ablation

Same pipeline with \(\mathcal{H}\) off (field noise only).

## Non-goals

- Full-trace diffusion as the main protocol  
- TGRS / `main.tex` edits until local metrics justify it  
