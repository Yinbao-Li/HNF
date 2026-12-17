# -*- coding: utf-8 -*-
"""α as local coordinates / structural deviation in mechanism space.

Legacy (Tier 2 / 2.5):
    K_real = K_prior ⊙ α
with K_prior a *named discrete regime*.

Unified reinterpretation:
    K_real = K(Θ* + δΘ_local)   or equivalently
    K_real = K(Θ*) ⊙ α
where Θ* is the domain's mechanism coordinate (empirical regime instance)
and α (or δΘ) encodes *local* departure from that coordinate — not a
generic residual relative to a universal Huygens prior.

This module does not change Tier-2 invertors; it provides the vocabulary
and helpers to map fitted multiplicative α into mechanism-space diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hnf.propagation_dynamics.unified.mechanism_coords import MechanismTheta


@dataclass
class MechanismDeviation:
    """Local structural deviation relative to a base mechanism coordinate Θ*."""

    theta_star: MechanismTheta
    # Multiplicative edge field (legacy slot), optional
    alpha: torch.Tensor | None = None
    # Optional local shift in regime coordinates (N or scalar)
    delta_delay: float | torch.Tensor = 0.0
    delta_spatial_mix: float | torch.Tensor = 0.0
    delta_heat_mix: float | torch.Tensor = 0.0
    note: str = (
        "α multiplies K(Θ*); δΘ shifts mechanism coordinates. "
        "Prefer reporting both when identifiable."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta_star": self.theta_star.to_dict(),
            "regime_coords": self.theta_star.regime_coords,
            "has_alpha": self.alpha is not None,
            "alpha_mean": float(self.alpha.mean()) if self.alpha is not None else None,
            "alpha_std": (
                float(self.alpha.float().std(unbiased=False))
                if self.alpha is not None and self.alpha.numel() > 0
                else None
            ),
            "delta_delay": _as_float(self.delta_delay),
            "delta_spatial_mix": _as_float(self.delta_spatial_mix),
            "delta_heat_mix": _as_float(self.delta_heat_mix),
            "note": self.note,
        }


def _as_float(x: float | torch.Tensor) -> float:
    if torch.is_tensor(x):
        return float(x.detach().float().mean().cpu())
    return float(x)


def wrap_legacy_alpha(
    theta_star: MechanismTheta,
    alpha: torch.Tensor,
) -> MechanismDeviation:
    """Re-label a Tier-2/2.5 multiplicative α under the unified vocabulary."""
    return MechanismDeviation(theta_star=theta_star, alpha=alpha)


def apply_alpha(
    amp: torch.Tensor,
    alpha: torch.Tensor | None,
) -> torch.Tensor:
    if alpha is None:
        return amp
    if alpha.ndim == amp.ndim - 1:
        return amp * alpha.unsqueeze(0)
    return amp * alpha
