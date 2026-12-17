# -*- coding: utf-8 -*-
"""Unified interaction kernel + temporal lag from mechanism coordinates Θ."""

from __future__ import annotations

import torch
import torch.nn as nn

from hnf.propagation_dynamics.unified.mechanism_coords import MechanismTheta


def _mask_diag(
    amp: torch.Tensor,
    station_mask: torch.Tensor | None,
    self_loop: bool = False,
) -> torch.Tensor:
    n = amp.size(-1)
    eye = torch.eye(n, device=amp.device, dtype=amp.dtype)
    while eye.ndim < amp.ndim:
        eye = eye.unsqueeze(0)
    if self_loop:
        amp = amp * (1.0 - eye) + eye
    else:
        amp = amp * (1.0 - eye)
    if station_mask is not None:
        m = station_mask if station_mask.dtype == torch.bool else station_mask.bool()
        pair = m.unsqueeze(-1) & m.unsqueeze(-2)
        amp = amp * pair.to(dtype=amp.dtype)
    return amp


def _normalize(amp: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return amp
    if mode == "column":
        col = amp.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        return amp / col
    if mode == "row":
        row = amp.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return amp / row
    raise ValueError(mode)


class UnifiedInteractionKernel(nn.Module):
    """Build (A_ij, τ_ij) from geometry G and continuous Θ.

    Spatial family (unnormalized, before normalize):
      A_wave  = exp(−γ r²) / (r+ε)
      A_graph = exp(−r / ℓ)
      A_heat  = exp(−r² / (4 D τ)) / sqrt(4 D τ)

    Blend:
      A_raw = (1−σ)(1−η) A_wave + σ(1−η) A_graph + η A_heat

    Temporal:
      τ_geo = r / (c·dt)
      τ     = round(δ · τ_geo)

    Damped-wave attenuation (ζ = damping):
      A ← A · exp(−ζ · τ_geo) before normalization
      (ζ=0 recovers undamped special cases used by Tier-1)
    """

    def __init__(self, theta: MechanismTheta | None = None, self_loop: bool = False):
        super().__init__()
        self.theta = (theta or MechanismTheta()).clamp()
        self.self_loop = bool(self_loop)

    def set_theta(self, theta: MechanismTheta) -> None:
        self.theta = theta.clamp()

    def raw_amplitudes(
        self,
        dist_ij: torch.Tensor,
        theta: MechanismTheta | None = None,
    ) -> dict[str, torch.Tensor]:
        th = (theta or self.theta).clamp()
        r = dist_ij.clamp_min(0.0)
        gamma = dist_ij.new_tensor(float(th.gamma))
        eps = float(th.eps)
        ell = dist_ij.new_tensor(max(float(th.length_scale), 1e-8))
        D = dist_ij.new_tensor(max(float(th.diffusivity), 1e-8))
        tau = dist_ij.new_tensor(max(float(th.diff_time), 1e-8))
        a_wave = torch.exp(-gamma * r * r) / (r + eps)
        a_graph = torch.exp(-r / ell)
        denom = (4.0 * D * tau).clamp_min(1e-8)
        a_heat = torch.exp(-(r * r) / denom) / (denom.sqrt() + max(eps, 1e-6))
        return {"wave": a_wave, "graph": a_graph, "heat": a_heat}

    def geometric_lag(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
    ) -> torch.Tensor:
        th = (theta or self.theta).clamp()
        c = dist_ij.new_tensor(max(float(th.wave_speed), 1e-3))
        if dt_sec.ndim == 0:
            dt = dt_sec.clamp_min(1e-6)
            geo = dist_ij / (c * dt)
        else:
            dt = dt_sec.clamp_min(1e-6).view(-1, *([1] * (dist_ij.ndim - 1)))
            geo = dist_ij / (c * dt)

        if th.lag_mode == "pick_delta" and p_rel_sec is not None:
            p = p_rel_sec
            if p.ndim == 1:
                dp = p.unsqueeze(0) - p.unsqueeze(1)
                while dp.ndim < dist_ij.ndim:
                    dp = dp.unsqueeze(0)
                if dp.shape != dist_ij.shape:
                    dp = dp.expand_as(dist_ij)
            else:
                dp = p.unsqueeze(1) - p.unsqueeze(2)
            pick = dp.clamp_min(0.0) / dt
            finite = torch.isfinite(dp)
            geo = torch.where(finite, pick, geo)
        return geo.clamp_min(0.0)

    def amplitude(
        self,
        dist_ij: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
        geo_lag: torch.Tensor | None = None,
        dt_sec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        th = (theta or self.theta).clamp()
        parts = self.raw_amplitudes(dist_ij, th)
        s = float(th.spatial_mix)
        h = float(th.heat_mix)
        amp = (
            (1.0 - h) * (1.0 - s) * parts["wave"]
            + (1.0 - h) * s * parts["graph"]
            + h * parts["heat"]
        )
        zeta = float(th.damping)
        if zeta > 0.0:
            if geo_lag is None:
                if dt_sec is None:
                    dt_sec = dist_ij.new_tensor(1.0)
                geo_lag = self.geometric_lag(dist_ij, dt_sec, theta=th)
            amp = amp * torch.exp(-zeta * geo_lag)
        amp = _mask_diag(amp, station_mask, self.self_loop)
        nu = float(th.norm_mix)
        if th.normalize == "none" and nu <= 0.0:
            return amp
        a_col = _normalize(amp, "column")
        a_row = _normalize(amp, "row")
        if nu <= 0.0 and th.normalize == "column":
            return a_col
        if nu >= 1.0 and th.normalize == "row":
            return a_row
        return (1.0 - nu) * a_col + nu * a_row

    def lag(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
        geo_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        th = (theta or self.theta).clamp()
        delay = float(th.delay)
        if delay <= 0.0 or th.lag_mode == "zero":
            return torch.zeros_like(dist_ij, dtype=torch.long)
        if geo_lag is None:
            geo_lag = self.geometric_lag(dist_ij, dt_sec, p_rel_sec=p_rel_sec, theta=th)
        return torch.round(geo_lag * delay).clamp_min(0).to(dtype=torch.long)

    def forward(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        th = theta or self.theta
        geo = self.geometric_lag(dist_ij, dt_sec, p_rel_sec=p_rel_sec, theta=th)
        amp = self.amplitude(
            dist_ij, station_mask, theta=th, geo_lag=geo, dt_sec=dt_sec
        )
        lag = self.lag(dist_ij, dt_sec, p_rel_sec=p_rel_sec, theta=th, geo_lag=geo)
        return amp, lag
