# -*- coding: utf-8 -*-
"""Continuous paths in mechanism space (regime continuum probes)."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from hnf.propagation_dynamics.unified.mechanism_coords import (
    MechanismTheta,
    interpolate_theta,
    named_theta,
)
from hnf.propagation_dynamics.unified.operator import UnifiedOperator


def path_thetas(
    start: str | MechanismTheta,
    end: str | MechanismTheta,
    n: int = 11,
) -> list[MechanismTheta]:
    a = named_theta(start) if isinstance(start, str) else start
    b = named_theta(end) if isinstance(end, str) else end
    us = np.linspace(0.0, 1.0, int(n))
    return [interpolate_theta(a, b, float(u)) for u in us]


@torch.no_grad()
def kernel_path_metrics(
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
    thetas: Sequence[MechanismTheta],
) -> list[dict]:
    """Along a Θ path: amp Frobenius continuity + mean lag."""
    rows = []
    prev_amp = None
    op = UnifiedOperator(thetas[0])
    for i, th in enumerate(thetas):
        op.set_theta(th)
        amp, lag = op.interaction(dist_ij, dt_sec)
        amp_f = amp.float()
        if prev_amp is None:
            d_amp = 0.0
        else:
            d_amp = float(torch.linalg.norm(amp_f - prev_amp).cpu())
        rows.append(
            {
                "u_index": i,
                "u": float(i / max(len(thetas) - 1, 1)),
                "theta": th.to_dict(),
                "regime_coords": th.regime_coords,
                "mean_lag": float(lag.float().mean().cpu()),
                "amp_fro": float(torch.linalg.norm(amp_f).cpu()),
                "amp_step_fro": d_amp,
            }
        )
        prev_amp = amp_f
    return rows


@torch.no_grad()
def probe_mse_along_path(
    x: torch.Tensor,
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
    thetas: Sequence[MechanismTheta],
) -> list[dict]:
    op = UnifiedOperator(thetas[0])
    rows = []
    prev = None
    for i, th in enumerate(thetas):
        op.set_theta(th)
        mse = float(op.probe_mse(x, dist_ij, dt_sec).cpu())
        step = 0.0 if prev is None else abs(mse - prev)
        rows.append(
            {
                "u_index": i,
                "u": float(i / max(len(thetas) - 1, 1)),
                "regime_coords": th.regime_coords,
                "probe_mse": mse,
                "mse_step": step,
            }
        )
        prev = mse
    return rows


def continuity_report(kernel_rows: list[dict], mse_rows: list[dict] | None = None) -> dict:
    """Conservative continuity gate: no NaNs; amp steps finite; no single jump >> median."""
    steps = [float(r["amp_step_fro"]) for r in kernel_rows[1:]]
    lags = [float(r["mean_lag"]) for r in kernel_rows]
    ok = all(np.isfinite(steps)) and all(np.isfinite(lags))
    med = float(np.median(steps)) if steps else 0.0
    mx = float(np.max(steps)) if steps else 0.0
    # allow one larger step when normalize mode snaps at u=0.5
    jump_ratio = mx / max(med, 1e-8)
    continuous_enough = bool(ok and (jump_ratio < 50.0 or mx < 1e-4))
    out = {
        "finite": bool(ok),
        "amp_step_median": med,
        "amp_step_max": mx,
        "amp_jump_ratio": float(jump_ratio),
        "mean_lag_start": lags[0] if lags else None,
        "mean_lag_end": lags[-1] if lags else None,
        "continuous_enough": continuous_enough,
    }
    if mse_rows:
        msteps = [float(r["mse_step"]) for r in mse_rows[1:]]
        out["mse_step_max"] = float(np.max(msteps)) if msteps else 0.0
        out["mse_finite"] = bool(all(np.isfinite(msteps)))
        out["continuous_enough"] = bool(
            out["continuous_enough"] and out["mse_finite"]
        )
    return out
