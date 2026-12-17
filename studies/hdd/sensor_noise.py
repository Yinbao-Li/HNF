# -*- coding: utf-8 -*-
"""STEAD event + noise mixing for HDD denoise supervision.

GT is the event waveform s; observation is y = s + scaled noise.
"""

from __future__ import annotations

from typing import Optional

import torch

P_WIN = 200  # samples after P for SNR reference (matches hnf.robust_aug)


def normalize_btc(x: torch.Tensor) -> torch.Tensor:
    """(B,T,C) per-trace demean/std."""
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)


def mix_real_noise(
    s: torch.Tensor,
    noise: torch.Tensor,
    snr_db: torch.Tensor,
    p_idx: Optional[torch.Tensor] = None,
    p_win: int = P_WIN,
) -> torch.Tensor:
    """Mix STEAD noise onto event waveforms at target SNR (dB).

    Args:
        s: (B,T,C) clean(er) event
        noise: (B,T,C) noise traces
        snr_db: (B,) target power(P-window or full) / power(noise)
        p_idx: (B,) P sample index; <0 → use full-trace power
    """
    s0 = s - s.mean(1, keepdim=True)
    n0 = noise - noise.mean(1, keepdim=True)
    b, t, _ = s0.shape
    device = s0.device

    if p_idx is None:
        p_idx = torch.full((b,), -1, device=device, dtype=torch.long)
    else:
        p_idx = p_idx.to(device=device, dtype=torch.long)

    sig_pow = torch.empty(b, device=device, dtype=s0.dtype)
    for i in range(b):
        p = int(p_idx[i].item())
        if 0 <= p < t:
            seg = s0[i, p : min(t, p + p_win)]
            sig_pow[i] = (seg - seg.mean(0, keepdim=True)).pow(2).mean()
        else:
            sig_pow[i] = s0[i].pow(2).mean()

    n_pow = n0.pow(2).mean(dim=(1, 2)).clamp_min(1e-12)
    scale = torch.sqrt(sig_pow / ((10.0 ** (snr_db.to(device) / 10.0)) * n_pow)).view(b, 1, 1)
    return s0 + n0 * scale


def snr_db_to_t(
    snr_db: torch.Tensor,
    timesteps: int,
    snr_lo: float = -5.0,
    snr_hi: float = 15.0,
    t_max_frac: float = 0.75,
) -> torch.Tensor:
    """Map SNR(dB) → discrete t in 1..ceil(T*t_max_frac) (gentler than full T)."""
    u = (snr_hi - snr_db.float()) / max(snr_hi - snr_lo, 1e-6)
    u = u.clamp(0.0, 1.0)
    t_hi = max(1, int(round(float(timesteps) * float(t_max_frac))))
    t = (u * float(t_hi)).ceil().long().clamp(1, t_hi)
    return t
