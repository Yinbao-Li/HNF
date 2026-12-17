# -*- coding: utf-8 -*-
"""Dynamical diagnostics along Θ(λ) — wave → damped-wave → diffusive."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from hnf.propagation_dynamics.unified.operator import UnifiedOperator
from hnf.propagation_dynamics.unified.theta_paths import (
    build_theta_path,
    phase_label,
    telegraph_relaxation,
)


@torch.no_grad()
def impulse_response_stats(
    op: UnifiedOperator,
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
    *,
    src: int = 0,
    t_horizon: int = 48,
) -> dict:
    """Inject δ_{src}(t=0); measure arrival time / width at other nodes via agg drive.

    Returns mean peak lag (wave-like = delayed sharp; diffusive = early/broad).
    """
    if dist_ij.ndim == 3:
        dist_ij = dist_ij[0]
    n = dist_ij.size(0)
    T = int(t_horizon)
    x = torch.zeros(1, n, T, device=dist_ij.device, dtype=dist_ij.dtype)
    x[0, src, 0] = 1.0
    amp, lag = op.interaction(dist_ij, dt_sec)
    agg = op.aggregate(x, amp, lag)  # (1,N,T)
    drive = agg[0]  # (N,T)
    peaks = []
    widths = []
    for j in range(n):
        if j == src:
            continue
        sig = drive[j].float().cpu().numpy()
        if not np.isfinite(sig).all() or float(np.max(np.abs(sig))) < 1e-12:
            continue
        t_peak = int(np.argmax(np.abs(sig)))
        peaks.append(t_peak)
        # width = second-moment around peak (samples)
        w = np.abs(sig)
        w = w / (w.sum() + 1e-12)
        ts = np.arange(T, dtype=np.float64)
        mu = float((w * ts).sum())
        var = float((w * (ts - mu) ** 2).sum())
        widths.append(float(np.sqrt(max(var, 0.0))))
    return {
        "n_targets": len(peaks),
        "mean_peak_time": float(np.mean(peaks)) if peaks else 0.0,
        "std_peak_time": float(np.std(peaks)) if peaks else 0.0,
        "mean_width": float(np.mean(widths)) if widths else 0.0,
        "median_peak_time": float(np.median(peaks)) if peaks else 0.0,
    }


@torch.no_grad()
def dynamics_along_path(
    path: Sequence[tuple[float, object]],
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
    x: torch.Tensor | None = None,
) -> list[dict]:
    """Full continuum dynamics table for one Θ(λ) path."""
    rows = []
    prev_amp = None
    prev_mse = None
    op = UnifiedOperator(path[0][1])  # type: ignore[arg-type]
    for i, (lam, th) in enumerate(path):
        op.set_theta(th)  # type: ignore[arg-type]
        amp, lag = op.interaction(dist_ij, dt_sec)
        amp_f = amp.float()
        d_amp = 0.0 if prev_amp is None else float(torch.linalg.norm(amp_f - prev_amp).cpu())
        mean_lag = float(lag.float().mean().cpu())
        imp = impulse_response_stats(op, dist_ij, dt_sec)
        mse = None
        d_mse = None
        if x is not None:
            mse = float(op.probe_mse(x, dist_ij, dt_sec).cpu())
            d_mse = 0.0 if prev_mse is None else abs(mse - prev_mse)
            prev_mse = mse
        coords = th.regime_coords  # type: ignore[union-attr]
        phase = phase_label(
            mean_lag,
            float(coords.get("damping", 0.0)),
            float(coords.get("heat_mix", 0.0)),
        )
        tel = telegraph_relaxation(float(lam))
        rows.append(
            {
                "i": i,
                "lambda": float(lam),
                "regime_coords": coords,
                "telegraph_proxy": tel,
                "mean_lag": mean_lag,
                "amp_step_fro": d_amp,
                "phase": phase,
                "impulse": imp,
                "probe_mse": mse,
                "mse_step": d_mse,
            }
        )
        prev_amp = amp_f
    return rows


def path_continuity_gate(rows: list[dict]) -> dict:
    """Gates for 'continuous dynamical space' claim (conservative)."""
    lags = [float(r["mean_lag"]) for r in rows]
    peaks = [float(r["impulse"]["mean_peak_time"]) for r in rows]
    amps = [float(r["amp_step_fro"]) for r in rows[1:]]
    phases = [r["phase"] for r in rows]
    finite = all(np.isfinite(lags + peaks + amps))
    # lag should be (weakly) monotone decreasing on wave→diffusion
    lag_diffs = np.diff(lags)
    monotone_lag = bool(np.all(lag_diffs <= 1e-6 + 0.05 * max(abs(lags[0]), 1e-6)))
    # damping bump present if mid damping > endpoints (telegraph path)
    damps = [float(r["regime_coords"].get("damping", 0.0)) for r in rows]
    mid = damps[len(damps) // 2] if damps else 0.0
    damping_bump = bool(mid + 1e-9 >= max(damps[0], damps[-1]))
    # phase sequence should visit wave-like then leave toward diffusive/instant
    has_wave = any(p == "wave_like" for p in phases[: max(1, len(phases) // 3)])
    has_diff = any(p in {"diffusive", "instantaneous_like"} for p in phases[-max(1, len(phases) // 3) :])
    has_damped = any(p == "damped_wave" for p in phases)
    jump = float(np.max(amps) / max(float(np.median(amps)), 1e-8)) if amps else 0.0
    continuous = bool(finite and jump < 80.0)
    return {
        "finite": finite,
        "continuous_enough": continuous,
        "amp_jump_ratio": jump,
        "lag_monotone_decreasing": monotone_lag,
        "damping_bump": damping_bump,
        "visits_wave_like": has_wave,
        "visits_damped_wave": has_damped,
        "visits_diffusive_or_instant": has_diff,
        "mean_lag_start": lags[0] if lags else None,
        "mean_lag_end": lags[-1] if lags else None,
        "phase_sequence": phases,
        "dynamical_space_pass": bool(
            continuous and monotone_lag and has_wave and has_diff
        ),
    }
