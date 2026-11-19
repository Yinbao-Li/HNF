# HDD local inference protocol sweep

- Best by −5 dB ΔP: **propose=gt|mix=0.50|blend=48**
- Huygens ΔP=+0.0827, Gaussian ΔP=+0.0954
- Huygens onset ΔMAE=-90.5 samples

Inference-only sweep on frozen local HDD ckpts. Centers from c2f/energy/gt; soft paste keeps (1-mix)*raw + mix*denoise in the P window.

- `propose=energy|mix=1.00|blend=32` −5 dB: H -0.1329 / G -0.1480
- `propose=c2f|mix=1.00|blend=48` −5 dB: H -0.1071 / G -0.1217
- `propose=c2f|mix=0.50|blend=48` −5 dB: H +0.0455 / G +0.0581
- `propose=c2f|mix=0.35|blend=48` −5 dB: H +0.0522 / G +0.0676
- `propose=gt|mix=0.50|blend=48` −5 dB: H +0.0827 / G +0.0954
