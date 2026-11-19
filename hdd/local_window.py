# -*- coding: utf-8 -*-
"""Local windows around key samples for physical-degradation diffusion."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def clamp_centers(centers: torch.Tensor, length: int, win: int) -> torch.Tensor:
    """centers (B,) → valid crop starts so [c-win//2, c-win//2+win) ⊂ [0,length)."""
    half = win // 2
    c = centers.long()
    start = (c - half).clamp(0, max(0, length - win))
    return start


def crop_windows(x: torch.Tensor, starts: torch.Tensor, win: int) -> torch.Tensor:
    """x (B,T,C) → (B,win,C) using per-batch starts."""
    b, t, c = x.shape
    starts = starts.long().to(x.device)
    # gather via pad if needed
    if t < win:
        x = F.pad(x.transpose(1, 2), (0, win - t)).transpose(1, 2)
        t = win
    outs = []
    for i in range(b):
        s0 = int(starts[i].item())
        outs.append(x[i, s0 : s0 + win])
    return torch.stack(outs, 0)


def paste_windows(
    full: torch.Tensor,
    patches: torch.Tensor,
    starts: torch.Tensor,
    blend: int = 32,
    mix: float = 1.0,
) -> torch.Tensor:
    """Paste (B,win,C) into full (B,T,C).

    mix=1 replaces the window (with edge ramp); mix<1 keeps (1-mix)*original + mix*patch.
    """
    out = full.clone()
    b, t, _ = full.shape
    win = patches.size(1)
    blend = max(0, min(blend, win // 4))
    mix = float(mix)
    for i in range(b):
        s0 = int(starts[i].item())
        s1 = min(t, s0 + win)
        w = s1 - s0
        if w <= 0:
            continue
        patch = patches[i, :w]
        orig = out[i, s0:s1]
        fused = (1.0 - mix) * orig + mix * patch
        if blend > 0 and w > 2 * blend:
            ramp = torch.ones(w, device=full.device, dtype=full.dtype)
            ramp[:blend] = torch.linspace(0, 1, blend, device=full.device, dtype=full.dtype)
            ramp[-blend:] = torch.linspace(1, 0, blend, device=full.device, dtype=full.dtype)
            ramp = ramp.view(w, 1)
            out[i, s0:s1] = orig * (1 - ramp) + fused * ramp
        else:
            out[i, s0:s1] = fused
    return out


def energy_peak_centers(x: torch.Tensor, search: Optional[torch.Tensor] = None, radius: int = 300) -> torch.Tensor:
    """Propose centers from mean-abs envelope; optional search around `search` (B,)."""
    env = x.abs().mean(-1)  # (B,T)
    b, t = env.shape
    centers = torch.empty(b, device=x.device, dtype=torch.long)
    for i in range(b):
        if search is not None and int(search[i].item()) >= 0:
            c0 = int(search[i].item())
            lo = max(0, c0 - radius)
            hi = min(t, c0 + radius + 1)
            centers[i] = lo + int(env[i, lo:hi].argmax().item())
        else:
            centers[i] = int(env[i].argmax().item())
    return centers


def gt_or_jitter_centers(p_idx: torch.Tensor, length: int, jitter: int = 0) -> torch.Tensor:
    """Training centers from labeled P with optional jitter."""
    c = p_idx.long().clone()
    bad = c < 0
    if bad.any():
        c = c.clone()
        c[bad] = length // 3
    if jitter > 0:
        c = c + torch.randint(-jitter, jitter + 1, c.shape, device=c.device)
    return c.clamp(0, length - 1)
