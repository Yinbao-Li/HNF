# -*- coding: utf-8 -*-
"""Synthetic multi-node fields with known propagation regime (T1 identifiability)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.rollout import delayed_gather
from hnf.propagation_dynamics.priors import build_prior

REGIME_INVENTORY = ("wave", "instantaneous", "diffusion", "graph_diffusion")


def random_geometry(n: int, seed: int, layout: str = "disk") -> torch.Tensor:
    """Return (N,N) pairwise distances in abstract units."""
    g = torch.Generator().manual_seed(int(seed))
    if layout == "disk":
        ang = torch.rand(n, generator=g) * 2 * math.pi
        rad = torch.sqrt(torch.rand(n, generator=g))
        xy = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], dim=-1)
    else:
        xy = torch.rand(n, 2, generator=g) * 2.0 - 1.0
    d = torch.cdist(xy, xy).clamp_min(0.0)
    # scale so mean off-diag ~ 0.5 (matches EEG/SST-ish prior hyper ranges)
    eye = torch.eye(n, dtype=torch.bool)
    mean = d[~eye].mean().clamp_min(1e-6)
    return d * (0.5 / mean)


@torch.no_grad()
def simulate_regime(
    regime: str,
    *,
    n_nodes: int = 16,
    t_steps: int = 64,
    seed: int = 0,
    noise: float = 0.05,
    drive_scale: float = 1.0,
    length_scale: float = 0.35,
    gamma: float = 2.0,
    wave_speed: float = 0.8,
    diffusivity: float = 0.08,
    diff_time: float = 1.0,
) -> dict[str, torch.Tensor | str | float]:
    """Generate one (N,T) window from known regime prior + affine response."""
    dist = random_geometry(n_nodes, seed=seed)
    dt = torch.tensor(1.0)
    prior = build_prior(
        regime,
        gamma=gamma,
        wave_speed=wave_speed,
        diffusivity=diffusivity,
        diff_time=diff_time,
        length_scale=length_scale,
    )
    amp, lag = prior(dist.unsqueeze(0), dt.view(1), None, lag_mode="geometry")
    amp, lag = amp[0], lag[0]
    resp = LocalResponse("affine")
    with torch.no_grad():
        # keep contractive: self small, neighbor moderate (avoids softplus blow-up)
        resp.w_self.fill_(0.2)
        resp.w_nb.fill_(0.45)
        resp.bias.fill_(-0.2)

    g = torch.Generator().manual_seed(int(seed) + 17)
    x = torch.zeros(n_nodes, t_steps)
    # sparse impulses in early context
    for k in range(3):
        i = int(torch.randint(0, n_nodes, (1,), generator=g).item())
        t0 = int(torch.randint(0, max(1, t_steps // 5), (1,), generator=g).item())
        x[i, t0] = float(torch.rand(1, generator=g).item() * drive_scale + 0.5)

    alpha = torch.ones(n_nodes, n_nodes, t_steps)
    eye = torch.eye(n_nodes, dtype=torch.bool)
    alpha[eye] = 0.0

    # teacher-forced generative step using GT amp/lag (same contract as RolloutPredictor)
    for t in range(t_steps - 1):
        state = x.unsqueeze(0)
        delayed = delayed_gather(state, lag.unsqueeze(0).long())
        msg = delayed[0, :, :, t] * amp * alpha[:, :, t]
        agg = msg.sum(dim=0)
        nxt = resp(x[:, t], agg)
        nxt = torch.nan_to_num(nxt, nan=0.0, posinf=1.0, neginf=0.0)
        if noise > 0:
            nxt = nxt + noise * torch.randn(n_nodes, generator=g)
        # soft saturation keeps envelopes in a probe-friendly range
        x[:, t + 1] = nxt.clamp(0.0, 3.0)

    return {
        "x": x.float(),
        "dist_ij_km": dist.float(),
        "dt_sec": dt.float(),
        "p_rel_sec": torch.zeros(n_nodes),
        "gt_regime": str(regime),
        "seed": int(seed),
        "mean_lag_gt": float(lag.float().mean().item()),
    }


def make_synth_dataset(
    gt_regime: str,
    n_windows: int,
    *,
    base_seed: int = 0,
    **kwargs,
) -> list[dict]:
    out = []
    for i in range(n_windows):
        s = simulate_regime(gt_regime, seed=base_seed + 1009 * i + 7, **kwargs)
        s["subject_id"] = f"{gt_regime}_g{i // 4}"
        s["source_id"] = f"{gt_regime}_w{i}"
        out.append(s)
    return out
