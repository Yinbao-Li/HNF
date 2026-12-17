"""Synthetic FMCW helpers — **development only**.

Production cross-domain validation uses public RadHAR data
(``studies/cross_domain/download_radhar.py`` + ``hnf/radhar_io.py``).
Do not use this module for published results.

Concept mapping (dev reference only):

  STEAD                         mmWave (this module)
  ─────                         ────────────────────
  station graph                 scatterers / range cells on 1-D axis (m)
  P arrival time                first-path reflection delay τ = 2R/c
  envelope (N,T)                slow-time × range-cell amplitudes
  wave_speed (km/s)             c (m/s) after unit scaling
  multi-station event           one chirp, multipath sum

Ground-truth generation uses the same ``simulate_regime`` rollout as
``hnf.propagation_dynamics.synth_regime`` so regime ablation is directly
comparable to STEAD / SST.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from hnf.propagation_dynamics.synth_regime import REGIME_INVENTORY, simulate_regime

C_LIGHT = 299_792_458.0  # m/s

__all__ = ["REGIME_INVENTORY", "C_LIGHT", "simulate_mmwave_regime_window", "make_mmwave_picking_trial"]


def range_line_geometry(
    n_nodes: int,
    seed: int,
    *,
    max_range_m: float = 8.0,
) -> torch.Tensor:
    """Pairwise range separations (km) for scatterers on a 1-D line."""
    g = torch.Generator().manual_seed(int(seed))
    r_m = torch.sort(torch.rand(n_nodes, generator=g) * max_range_m)[0]
    d_m = (r_m.unsqueeze(1) - r_m.unsqueeze(0)).abs()
    return (d_m / 1000.0).float()


def two_way_delay_sec(range_m: torch.Tensor) -> torch.Tensor:
    """Round-trip delay to each scatterer (s)."""
    return 2.0 * range_m / C_LIGHT


@torch.no_grad()
def simulate_mmwave_regime_window(
    regime: str,
    *,
    n_nodes: int = 24,
    t_steps: int = 64,
    seed: int = 0,
    noise: float = 0.04,
    max_range_m: float = 8.0,
    slow_time_dt_sec: float = 0.02,
    wave_speed: float = 0.15,
) -> dict:
    """One (N,T) window + geometry for unified regime ablation (STEAD-compatible keys)."""
    if regime not in REGIME_INVENTORY:
        raise ValueError(regime)
    dist_km = range_line_geometry(n_nodes, seed, max_range_m=max_range_m)
    # Override distance in simulate by post-hoc replace — simulate_regime builds its own.
    # Re-run rollout with mmWave-ish hyperparams.
    out = simulate_regime(
        regime,
        n_nodes=n_nodes,
        t_steps=t_steps,
        seed=seed,
        noise=noise,
        length_scale=float(max_range_m / 1000.0) * 0.4,
        gamma=2.5,
        wave_speed=wave_speed,
        diffusivity=0.06,
        diff_time=slow_time_dt_sec,
    )
    # Replace geometry with explicit range line (km).
    g = torch.Generator().manual_seed(int(seed))
    r_m = torch.sort(torch.rand(n_nodes, generator=g) * max_range_m)[0]
    dist_km = (r_m.unsqueeze(1) - r_m.unsqueeze(0)).abs() / 1000.0
    p_rel = two_way_delay_sec(r_m)
    p_rel = p_rel - p_rel.min()
    return {
        "x": out["x"],
        "dist_ij_km": dist_km.float(),
        "dt_sec": torch.tensor(float(slow_time_dt_sec)),
        "p_rel_sec": p_rel.float(),
        "gt_regime": regime,
        "seed": int(seed),
        "range_m": r_m.float(),
        "domain": "mmwave_synth",
    }


def make_mmwave_picking_trial(
    *,
    t_steps: int = 128,
    n_channels: int = 16,
    seed: int = 0,
    pre_sec: float = 0.02,
    chirp_period_sec: float = 0.04,
    n_paths: int = 3,
) -> dict:
    """Single (T,C) trial with known first-path onset — STEAD picking batch compatible.

    Channels = virtual RX / angle bins; slow-time axis = post-chirp frames.
    First path arrives at ``pre_sec``; later paths are multipath echoes.
    """
    rng = np.random.default_rng(seed)
    rate = t_steps / chirp_period_sec
    t = np.arange(t_steps, dtype=np.float64) / rate
    x = np.zeros((t_steps, n_channels), dtype=np.float32)

    onset = pre_sec
    path_delays = [onset]
    for _ in range(n_paths - 1):
        path_delays.append(onset + float(rng.uniform(0.008, 0.025)))

    for c in range(n_channels):
        phase = float(rng.uniform(0, 2 * math.pi))
        for k, td in enumerate(path_delays):
            amp = 1.0 / (1.0 + 0.5 * k) * float(rng.uniform(0.6, 1.0))
            width = 0.004 + 0.001 * k
            bump = amp * np.exp(-0.5 * ((t - td) / width) ** 2)
            x[:, c] += bump * np.cos(phase + 2 * math.pi * 77e9 * 1e-6 * (t - td) * 0.01)
        x[:, c] += 0.03 * rng.normal(size=t_steps)

    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)
    p_idx = int(round(onset * rate))
    p_idx = min(t_steps - 1, max(0, p_idx))
    return {
        "x": x.astype(np.float32),
        "p_idx": p_idx,
        "pre_sec": float(pre_sec),
        "rate": float(rate),
        "chirp_period_sec": float(chirp_period_sec),
        "path_delays_sec": path_delays,
    }


def make_regime_dataset(
    *,
    n_windows: int = 16,
    seeds: Optional[list[int]] = None,
    **kw,
) -> list[dict]:
    seeds = seeds or list(range(n_windows))
    rows = []
    for i, s in enumerate(seeds):
        regime = REGIME_INVENTORY[i % len(REGIME_INVENTORY)]
        rows.append(simulate_mmwave_regime_window(regime, seed=s, **kw))
    return rows
