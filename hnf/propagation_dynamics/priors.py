# -*- coding: utf-8 -*-
"""Propagation Dynamics — unified prior propagators.

Regimes share the rollout contract: (amplitude A_ij, integer lag τ_ij).
K_prior messages: A_ij · s_i(t − τ_ij); reality uses A_ij·α_ij.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from hnf.huygens_deviation.prior_kernel import HuygensPriorKernel

PriorKind = Literal[
    "wave",
    "instantaneous",
    "diffusion",
    "graph_diffusion",
    "graph_diffusion_rdg",
]


def _mask_amp(
    amp: torch.Tensor,
    station_mask: torch.Tensor | None,
    self_loop: bool,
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


class InstantaneousPrior(nn.Module):
    """Geometry-weighted coupling with lag ≡ 0 (volume-conduction-like / mean-field)."""

    def __init__(
        self,
        gamma: float = 2.0,
        eps: float = 1e-3,
        row_normalize: bool = True,
        self_loop: bool = False,
    ):
        super().__init__()
        self.register_buffer("log_gamma", torch.tensor(math.log(max(gamma, 1e-12))))
        self.eps = float(eps)
        self.row_normalize = bool(row_normalize)
        self.self_loop = bool(self_loop)

    @property
    def gamma(self) -> torch.Tensor:
        return self.log_gamma.exp()

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt_sec, p_rel_sec, lag_mode
        r = dist_ij_km.clamp_min(0.0)
        amp = torch.exp(-self.gamma * r * r) / (r + self.eps)
        amp = _mask_amp(amp, station_mask, self.self_loop)
        if self.row_normalize:
            col = amp.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            amp = amp / col
        lag = torch.zeros_like(dist_ij_km, dtype=torch.long)
        return amp, lag


class DiffusionPrior(nn.Module):
    """Heat-kernel style weights on embedded distances; lag ≡ 0.

    A_ij ∝ exp(−r² / (4 D τ)) / (4π D τ)^{d/2 proxy}, with row-normalization option.
    """

    def __init__(
        self,
        diffusivity: float = 0.05,
        diff_time: float = 1.0,
        eps: float = 1e-6,
        row_normalize: bool = True,
        self_loop: bool = False,
    ):
        super().__init__()
        self.register_buffer("log_D", torch.tensor(math.log(max(diffusivity, 1e-8))))
        self.register_buffer("log_tau", torch.tensor(math.log(max(diff_time, 1e-8))))
        self.eps = float(eps)
        self.row_normalize = bool(row_normalize)
        self.self_loop = bool(self_loop)

    @property
    def D(self) -> torch.Tensor:
        return self.log_D.exp()

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp()

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt_sec, p_rel_sec, lag_mode
        r2 = dist_ij_km.clamp_min(0.0).pow(2)
        denom = (4.0 * self.D * self.tau).clamp_min(1e-8)
        amp = torch.exp(-r2 / denom) / (denom.sqrt() + self.eps)
        amp = _mask_amp(amp, station_mask, self.self_loop)
        if self.row_normalize:
            # normalize over sources i for each destination j → columns sum ~1
            col = amp.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            amp = amp / col
        lag = torch.zeros_like(dist_ij_km, dtype=torch.long)
        return amp, lag


class GraphDiffusionPrior(nn.Module):
    """One-step graph diffusion / random-walk prior on a distance graph; lag ≡ 0.

    W_ij = exp(−r/ℓ) (i≠j), P = D^{-1} W (row-stochastic), A = P^T for i→j messages
    consistent with rollout aggregation over sources.
    """

    def __init__(self, length_scale: float = 0.05, eps: float = 1e-6, self_loop: bool = False):
        super().__init__()
        self.register_buffer("log_ell", torch.tensor(math.log(max(length_scale, 1e-8))))
        self.eps = float(eps)
        self.self_loop = bool(self_loop)

    @property
    def ell(self) -> torch.Tensor:
        return self.log_ell.exp()

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt_sec, p_rel_sec, lag_mode
        r = dist_ij_km.clamp_min(0.0)
        w = torch.exp(-r / self.ell.clamp_min(1e-6))
        w = _mask_amp(w, station_mask, self.self_loop)
        # row-stochastic over destinations from each source, then use as i→j amp
        row = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        amp = w / row
        lag = torch.zeros_like(dist_ij_km, dtype=torch.long)
        return amp, lag


class GraphDiffusionRDGPrior(nn.Module):
    """Graph diffusion + frozen range-dependent gain **after** row-normalization.

    Phase-B reinjection: \(A = \\mathrm{row\\_norm}(e^{-r/\\ell})\\odot g(r)\),
    \(g=\\mathrm{softplus}(b_0+b_1\\hat r+b_2\\hat r^2)\).

    Applying \(g\) *before* normalization is washed out when \(\\ell\) is small
    (few dominant neighbors per row share similar \(r\)). Post-norm \(g\) matches
    the α multiply slot: \(K'=K_{\mathrm{prior}}\\odot g\).
    """

    def __init__(
        self,
        length_scale: float = 0.05,
        b0: float = 0.5413,
        b1: float = 0.0,
        b2: float = 0.0,
        eps: float = 1e-6,
        self_loop: bool = False,
    ):
        super().__init__()
        self.register_buffer("log_ell", torch.tensor(math.log(max(length_scale, 1e-8))))
        self.register_buffer("rdg_b0", torch.tensor(float(b0)))
        self.register_buffer("rdg_b1", torch.tensor(float(b1)))
        self.register_buffer("rdg_b2", torch.tensor(float(b2)))
        self.eps = float(eps)
        self.self_loop = bool(self_loop)

    @property
    def ell(self) -> torch.Tensor:
        return self.log_ell.exp()

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt_sec, p_rel_sec, lag_mode
        r = dist_ij_km.clamp_min(0.0)
        w = torch.exp(-r / self.ell.clamp_min(1e-6))
        w = _mask_amp(w, station_mask, self.self_loop)
        row = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        amp = w / row
        n = r.size(-1)
        eye = torch.eye(n, device=r.device, dtype=torch.bool)
        while eye.ndim < r.ndim:
            eye = eye.unsqueeze(0)
        off = r.masked_select(~eye)
        mean = off.mean().clamp_min(1e-6) if off.numel() else r.new_tensor(1.0)
        rhat = r / mean
        g = torch.nn.functional.softplus(
            self.rdg_b0 + self.rdg_b1 * rhat + self.rdg_b2 * rhat * rhat
        )
        amp = amp * g
        lag = torch.zeros_like(dist_ij_km, dtype=torch.long)
        return amp, lag


class WavePrior(nn.Module):
    """Thin wrapper: Huygens / wave prior with finite lag (legacy Phase-1).

    Column-normalizes amplitude so multi-step rollouts stay scale-matched with
    diffusion / graph_diffusion / instantaneous regimes.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        wave_speed_km_s: float = 2.0,
        eps: float = 1e-3,
        self_loop: bool = False,
        row_normalize: bool = True,
    ):
        super().__init__()
        self.inner = HuygensPriorKernel(
            gamma=gamma,
            wave_speed_km_s=wave_speed_km_s,
            eps=eps,
            self_loop=self_loop,
        )
        self.row_normalize = bool(row_normalize)

    def forward(
        self,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        amp, lag = self.inner(
            dist_ij_km,
            dt_sec,
            station_mask=station_mask,
            p_rel_sec=p_rel_sec,
            lag_mode=lag_mode,
        )
        if self.row_normalize:
            col = amp.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            amp = amp / col
        return amp, lag


def build_prior(
    kind: PriorKind | str,
    *,
    gamma: float = 2.0,
    wave_speed: float = 2.0,
    diffusivity: float = 0.05,
    diff_time: float = 1.0,
    length_scale: float = 0.05,
    eps: float = 1e-3,
    rdg_b0: float = 0.5413,
    rdg_b1: float = 0.0,
    rdg_b2: float = 0.0,
) -> nn.Module:
    k = str(kind).lower().strip()
    if k in {"wave", "huygens"}:
        return WavePrior(gamma=gamma, wave_speed_km_s=wave_speed, eps=eps)
    if k in {"instantaneous", "instant", "lag0"}:
        return InstantaneousPrior(gamma=gamma, eps=eps)
    if k == "diffusion":
        return DiffusionPrior(diffusivity=diffusivity, diff_time=diff_time, eps=eps)
    if k in {"graph_diffusion", "graph-diffusion", "graph"}:
        return GraphDiffusionPrior(length_scale=length_scale, eps=eps)
    if k in {"graph_diffusion_rdg", "graph-diffusion-rdg", "graph_rdg"}:
        return GraphDiffusionRDGPrior(
            length_scale=length_scale,
            b0=rdg_b0,
            b1=rdg_b1,
            b2=rdg_b2,
            eps=eps,
        )
    raise ValueError(f"Unknown prior kind: {kind!r}")
