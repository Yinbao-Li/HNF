# -*- coding: utf-8 -*-
"""Principled continuous paths Θ(λ) in mechanism space.

Physical motivation (telegrapher / Cattaneo):
    ∂²u/∂t² + (1/τ_rel) ∂u/∂t = c² ∇²u
  - τ_rel → ∞  → wave
  - τ_rel → 0 with D=c² τ_rel → diffusion
  - finite τ_rel → damped-wave

Discrete proxy on the unified (A,τ) contract:
  λ∈[0,1] maps to (δ, η, ζ) = (delay, heat_mix, travel-time damping)
  so the path is not a free blend of three unrelated models, but a
  one-parameter dynamical family with an interpretable intermediate.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from dataclasses import replace

from hnf.propagation_dynamics.unified.mechanism_coords import (
    MechanismTheta,
    named_theta,
)

PathKind = Literal[
    "wave_to_diffusion",
    "wave_to_instantaneous",
    "instantaneous_to_diffusion",
    "wave_to_graph_diffusion",
]


def telegraph_relaxation(lambda_: float) -> dict[str, float]:
    """Map λ→{delay, heat_mix, damping} for wave→damped-wave→diffusion.

    λ=0 → wave (δ=1, η=0, ζ=0)
    λ=½ → damped-wave peak damping (ζ max)
    λ=1 → diffusion (δ=0, η=1, ζ=0)
    """
    lam = float(min(1.0, max(0.0, lambda_)))
    # lag dies as (1-λ)² so mid-path still carries residual delay
    delay = (1.0 - lam) ** 2
    heat_mix = lam**2
    # bump function: zero at endpoints, max at λ=1/2
    damping = 4.0 * lam * (1.0 - lam)
    return {
        "lambda": lam,
        "delay": delay,
        "heat_mix": heat_mix,
        "damping": damping,
        "spatial_mix": 0.0,
        "norm_mix": 0.0,
    }


def theta_wave_to_diffusion(
    lambda_: float,
    *,
    wave_speed: float = 2.0,
    gamma: float = 2.0,
    diffusivity: float = 0.05,
    diff_time: float = 1.0,
) -> MechanismTheta:
    """Θ(λ): λ=0→wave, λ=1→diffusion, mid→damped-wave."""
    p = telegraph_relaxation(lambda_)
    return MechanismTheta(
        delay=p["delay"],
        spatial_mix=0.0,
        heat_mix=p["heat_mix"],
        norm_mix=0.0,
        damping=p["damping"],
        gamma=gamma,
        wave_speed=wave_speed,
        eps=1e-3 if p["lambda"] < 0.5 else 1e-6,
        diffusivity=diffusivity,
        diff_time=diff_time,
        normalize="column",
        lag_mode="geometry",
    )


def theta_wave_to_instantaneous(lambda_: float, **kw) -> MechanismTheta:
    """Θ(λ): only delay coordinate; spatial form fixed (wave amp)."""
    lam = float(min(1.0, max(0.0, lambda_)))
    base = named_theta("wave", **{k: v for k, v in kw.items() if k in MechanismTheta.__dataclass_fields__})
    return replace(
        base,
        delay=1.0 - lam,
        damping=0.0,
        heat_mix=0.0,
        spatial_mix=0.0,
        norm_mix=0.0,
    )


def theta_instantaneous_to_diffusion(lambda_: float, **kw) -> MechanismTheta:
    """Θ(λ): lag≡0; blend wave-amp → heat (memoryless spatial family)."""
    lam = float(min(1.0, max(0.0, lambda_)))
    return MechanismTheta(
        delay=0.0,
        spatial_mix=0.0,
        heat_mix=lam,
        norm_mix=0.0,
        damping=0.0,
        gamma=float(kw.get("gamma", 2.0)),
        wave_speed=float(kw.get("wave_speed", 2.0)),
        eps=1e-3 if lam < 0.5 else 1e-6,
        diffusivity=float(kw.get("diffusivity", 0.05)),
        diff_time=float(kw.get("diff_time", 1.0)),
        normalize="column",
        lag_mode="geometry",
    )


def theta_wave_to_graph_diffusion(lambda_: float, length_scale: float = 0.05, **kw) -> MechanismTheta:
    """Θ(λ): wave → graph_diffusion (delay↓, spatial_mix↑, norm_mix↑)."""
    lam = float(min(1.0, max(0.0, lambda_)))
    return MechanismTheta(
        delay=(1.0 - lam) ** 2,
        spatial_mix=lam,
        heat_mix=0.0,
        norm_mix=lam,
        damping=4.0 * lam * (1.0 - lam) * 0.5,  # milder mid damping
        gamma=float(kw.get("gamma", 2.0)),
        wave_speed=float(kw.get("wave_speed", 2.0)),
        eps=1e-3 if lam < 0.5 else 1e-6,
        length_scale=float(length_scale),
        normalize="column" if lam < 0.5 else "row",
        lag_mode="geometry",
    )


def build_theta_path(
    kind: PathKind | str,
    n: int = 21,
    **kwargs,
) -> list[tuple[float, MechanismTheta]]:
    """Return [(λ, Θ(λ))] on a uniform grid."""
    kind = str(kind)
    lambdas = np.linspace(0.0, 1.0, int(n))
    out: list[tuple[float, MechanismTheta]] = []
    for lam in lambdas:
        if kind in {"wave_to_diffusion", "wave_diffusion", "telegraph"}:
            th = theta_wave_to_diffusion(float(lam), **kwargs)
        elif kind in {"wave_to_instantaneous", "wave_instant"}:
            th = theta_wave_to_instantaneous(float(lam), **kwargs)
        elif kind in {"instantaneous_to_diffusion", "instant_diffusion"}:
            th = theta_instantaneous_to_diffusion(float(lam), **kwargs)
        elif kind in {"wave_to_graph_diffusion", "wave_graph"}:
            th = theta_wave_to_graph_diffusion(float(lam), **kwargs)
        else:
            raise ValueError(f"Unknown path kind: {kind}")
        out.append((float(lam), th))
    return out


def phase_label(mean_lag: float, damping: float, heat_mix: float) -> str:
    """Coarse dynamical phase along the continuum (interpretable, not a hard claim)."""
    if mean_lag >= 0.35 and damping < 0.35 and heat_mix < 0.35:
        return "wave_like"
    if mean_lag >= 0.08 and damping >= 0.35:
        return "damped_wave"
    if mean_lag < 0.08 and heat_mix >= 0.5:
        return "diffusive"
    if mean_lag < 0.08 and heat_mix < 0.5:
        return "instantaneous_like"
    return "transitional"
