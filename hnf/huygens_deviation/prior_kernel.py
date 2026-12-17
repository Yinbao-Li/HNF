# -*- coding: utf-8 -*-
"""Fixed / weakly parametric Huygens prior kernel on a station graph."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class HuygensPriorKernel(nn.Module):
    """Geometry-based prior K_H(i→j) with causal travel-time lag.

    Amplitude (static edge weight):
        A_ij = 1 / (r_ij + eps) * exp(-γ r_ij^2)   (i ≠ j)
        A_ii = 0

    Lag (samples), for message i→j:
        geometry:   round(r_ij / (c·dt))
        pick_delta: round(max(0, p_j - p_i) / dt)
        hybrid:     pick_delta when both P finite, else geometry
    """

    def __init__(
        self,
        gamma: float = 1e-4,
        wave_speed_km_s: float = 6.0,
        eps: float = 1.0,
        learnable_gamma: bool = False,
        learnable_wave_speed: bool = False,
        self_loop: bool = False,
    ):
        super().__init__()
        if learnable_gamma:
            self.log_gamma = nn.Parameter(torch.tensor(math.log(max(gamma, 1e-12))))
        else:
            self.register_buffer("log_gamma", torch.tensor(math.log(max(gamma, 1e-12))))
        if learnable_wave_speed:
            self.log_c = nn.Parameter(torch.tensor(math.log(max(wave_speed_km_s, 1e-3))))
        else:
            self.register_buffer("log_c", torch.tensor(math.log(max(wave_speed_km_s, 1e-3))))
        self.eps = float(eps)
        self.self_loop = bool(self_loop)

    @property
    def gamma(self) -> torch.Tensor:
        return self.log_gamma.exp()

    @property
    def wave_speed(self) -> torch.Tensor:
        return self.log_c.exp()

    def amplitude(
        self,
        dist_ij_km: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return A ∈ R^{..., N, N} (≥0), zero on diagonal unless self_loop."""
        r = dist_ij_km.clamp_min(0.0)
        amp = (1.0 / (r + self.eps)) * torch.exp(-self.gamma * r * r)
        eye = torch.eye(r.size(-1), device=r.device, dtype=r.dtype)
        while eye.ndim < amp.ndim:
            eye = eye.unsqueeze(0)
        if self.self_loop:
            amp = amp * (1.0 - eye) + eye
        else:
            amp = amp * (1.0 - eye)
        if station_mask is not None:
            m = station_mask if station_mask.dtype == torch.bool else station_mask.bool()
            pair = m.unsqueeze(-1) & m.unsqueeze(-2)
            amp = amp * pair.to(dtype=amp.dtype)
        return amp

    def lag_samples(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> torch.Tensor:
        """Integer lag matrix ≥0 for messages i→j."""
        if lag_mode not in {"geometry", "pick_delta", "hybrid", "zero"}:
            raise ValueError(f"Unknown lag_mode: {lag_mode}")

        if lag_mode == "zero":
            return torch.zeros_like(dist_ij_km, dtype=torch.long)

        c = self.wave_speed.clamp_min(1e-3)
        if dt_sec.ndim == 0:
            dt = dt_sec.clamp_min(1e-6)
            geo = torch.round(dist_ij_km / (c * dt))
        else:
            dt = dt_sec.clamp_min(1e-6).view(-1, *([1] * (dist_ij_km.ndim - 1)))
            geo = torch.round(dist_ij_km / (c * dt))

        if lag_mode == "geometry" or p_rel_sec is None:
            return geo.clamp_min(0).to(dtype=torch.long)

        p = p_rel_sec
        if p.ndim == 1:
            # [i,j] = p[j] - p[i]
            dp = p.unsqueeze(0) - p.unsqueeze(1)
            while dp.ndim < dist_ij_km.ndim:
                dp = dp.unsqueeze(0)
            if dp.shape != dist_ij_km.shape:
                dp = dp.expand_as(dist_ij_km)
        else:
            # (B,N) → [b,i,j] = p[b,j] - p[b,i]
            dp = p.unsqueeze(1) - p.unsqueeze(2)

        pick_lag = torch.round(dp.clamp_min(0.0) / dt)
        finite = torch.isfinite(dp)
        lag = torch.where(finite, pick_lag, geo)
        return lag.clamp_min(0).nan_to_num(0).to(dtype=torch.long)

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (amplitude, lag_samples)."""
        return (
            self.amplitude(dist_ij_km, station_mask),
            self.lag_samples(
                dist_ij_km, dt_sec, p_rel_sec=p_rel_sec, lag_mode=lag_mode
            ),
        )
