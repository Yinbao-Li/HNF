# -*- coding: utf-8 -*-
"""Unified Physical Computational Primitive — mechanism coordinates Θ.

A real system is modeled as one local state-transition operator

    X̂ = P(X; G, Θ, α)

where wave / instantaneous / (graph-)diffusion are **points or limits**
of a continuous mechanism coordinate Θ — not a discrete mixture of
independent models.

Compositional multi-primitive mixture is PAUSED; see
``docs/propagation_dynamics/COMPOSITIONAL_MECHANISMS.md``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal


NormMode = Literal["column", "row", "none"]
SpatialFamily = Literal["wave_amp", "graph_exp", "heat", "blend"]


@dataclass(frozen=True)
class MechanismTheta:
    """Interpretable structural parameters of the unified operator.

    Primary regime coordinates (continuous):
      - delay δ ∈ [0, 1]: 0 → lag≡0; 1 → full geometric travel-time lag
      - spatial_mix σ ∈ [0, 1]: 0 → wave/instantaneous amplitude shape;
        1 → graph-diffusion exponential shape (blend in unnormalized space)
      - heat_mix η ∈ [0, 1]: blend toward continuum heat-kernel (diffusion)
      - norm_mix ν ∈ [0, 1]: 0 → column-normalize; 1 → row-normalize
        (soft blend of the two normalized kernels)
      - damping ζ ≥ 0: travel-time attenuation exp(−ζ · τ_geo) — damped-wave

    Auxiliary physical scales (matched to legacy priors at special cases):
      gamma, wave_speed, eps, length_scale, diffusivity, diff_time
    """

    delay: float = 1.0
    spatial_mix: float = 0.0
    heat_mix: float = 0.0
    norm_mix: float = 0.0
    damping: float = 0.0
    gamma: float = 2.0
    wave_speed: float = 2.0
    eps: float = 1e-3
    length_scale: float = 0.05
    diffusivity: float = 0.05
    diff_time: float = 1.0
    normalize: NormMode = "column"
    lag_mode: str = "geometry"

    def clamp(self) -> "MechanismTheta":
        return replace(
            self,
            delay=float(min(1.0, max(0.0, self.delay))),
            spatial_mix=float(min(1.0, max(0.0, self.spatial_mix))),
            heat_mix=float(min(1.0, max(0.0, self.heat_mix))),
            norm_mix=float(min(1.0, max(0.0, self.norm_mix))),
            damping=float(max(0.0, self.damping)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.clamp())

    @property
    def regime_coords(self) -> dict[str, float]:
        """Low-dimensional mechanism coordinates for plots / α reinterpretation."""
        t = self.clamp()
        return {
            "delay": float(t.delay),
            "spatial_mix": float(t.spatial_mix),
            "heat_mix": float(t.heat_mix),
            "norm_mix": float(t.norm_mix),
            "damping": float(t.damping),
        }


# Named empirical instances (Tier-1 domains)
NAMED_REGIMES: dict[str, MechanismTheta] = {
    "wave": MechanismTheta(
        delay=1.0,
        spatial_mix=0.0,
        heat_mix=0.0,
        norm_mix=0.0,
        damping=0.0,
        gamma=2.0,
        wave_speed=2.0,
        eps=1e-3,
        normalize="column",
        lag_mode="geometry",
    ),
    "instantaneous": MechanismTheta(
        delay=0.0,
        spatial_mix=0.0,
        heat_mix=0.0,
        norm_mix=0.0,
        damping=0.0,
        gamma=2.0,
        wave_speed=2.0,
        eps=1e-3,
        normalize="column",
        lag_mode="geometry",
    ),
    "graph_diffusion": MechanismTheta(
        delay=0.0,
        spatial_mix=1.0,
        heat_mix=0.0,
        norm_mix=1.0,
        damping=0.0,
        length_scale=0.05,
        eps=1e-6,
        normalize="row",
        lag_mode="geometry",
    ),
    "graph_diffusion_sst_closure": MechanismTheta(
        # SST H1c′ support
        delay=0.0,
        spatial_mix=1.0,
        heat_mix=0.0,
        norm_mix=1.0,
        damping=0.0,
        length_scale=0.5,
        eps=1e-6,
        normalize="row",
        lag_mode="geometry",
    ),
    "diffusion": MechanismTheta(
        delay=0.0,
        spatial_mix=0.0,
        heat_mix=1.0,
        norm_mix=0.0,
        damping=0.0,
        diffusivity=0.05,
        diff_time=1.0,
        eps=1e-6,
        normalize="column",
        lag_mode="geometry",
    ),
    "damped_wave": MechanismTheta(
        # Midpoint of wave→diffusion telegraph path (λ=0.5)
        delay=0.25,
        spatial_mix=0.0,
        heat_mix=0.25,
        norm_mix=0.0,
        damping=1.0,
        gamma=2.0,
        wave_speed=2.0,
        eps=1e-3,
        diffusivity=0.05,
        diff_time=1.0,
        normalize="column",
        lag_mode="geometry",
    ),
}


def named_theta(name: str, **overrides: Any) -> MechanismTheta:
    key = str(name).lower().strip()
    if key not in NAMED_REGIMES:
        raise KeyError(f"Unknown named regime {name!r}; known={list(NAMED_REGIMES)}")
    base = NAMED_REGIMES[key]
    if not overrides:
        return base
    return replace(base, **overrides)


def interpolate_theta(a: MechanismTheta, b: MechanismTheta, u: float) -> MechanismTheta:
    """Linear path in mechanism coordinates (u∈[0,1])."""
    u = float(min(1.0, max(0.0, u)))
    v = 1.0 - u

    def lerp(x, y):
        return v * float(x) + u * float(y)

    # Prefer continuous norm_mix; keep legacy normalize label for bookkeeping
    norm_mix = lerp(
        getattr(a, "norm_mix", 0.0 if a.normalize == "column" else 1.0),
        getattr(b, "norm_mix", 0.0 if b.normalize == "column" else 1.0),
    )
    normalize: NormMode = "column" if norm_mix < 0.5 else "row"
    lag_mode = a.lag_mode if u < 0.5 else b.lag_mode
    return MechanismTheta(
        delay=lerp(a.delay, b.delay),
        spatial_mix=lerp(a.spatial_mix, b.spatial_mix),
        heat_mix=lerp(a.heat_mix, b.heat_mix),
        norm_mix=norm_mix,
        damping=lerp(getattr(a, "damping", 0.0), getattr(b, "damping", 0.0)),
        gamma=lerp(a.gamma, b.gamma),
        wave_speed=lerp(a.wave_speed, b.wave_speed),
        eps=lerp(a.eps, b.eps),
        length_scale=lerp(a.length_scale, b.length_scale),
        diffusivity=lerp(a.diffusivity, b.diffusivity),
        diff_time=lerp(a.diff_time, b.diff_time),
        normalize=normalize,
        lag_mode=lag_mode,
    )
