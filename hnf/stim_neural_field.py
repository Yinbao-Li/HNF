# -*- coding: utf-8 -*-
"""Stimulated neural-field PNF kernels for DANDI:000458-style experiments.

Known source q(xs, τ) (cortical electrical stimulation) drives a causal Green
probe; sparse surface observations y_sparse constrain θ; held-out surface and
depth LFP provide orthogonal validation.

v1 kernels (compare, do not over-merge):
  - diffusion
  - damped_wave
  - hybrid (learnable mix π)
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


Principle = Literal["diffusion", "damped_wave", "hybrid"]


def _inv_softplus(x: float) -> float:
    """Map positive physical value → unconstrained Softplus pre-image."""
    x = max(float(x), 1e-4)
    # log(expm1(x)); stable for moderate x
    import math

    if x > 20:
        return x  # softplus(x)≈x
    return float(math.log(math.expm1(x)))


class StimGreenProbe(nn.Module):
    """Scalar-parameter causal Green probe on electrode graphs.

    Parameters (physics-indexed, readable):
      gamma   — spatial attenuation
      eta     — temporal damping
      omega   — oscillatory carrier (wave branch)
      c       — propagation support / speed scale
      log_D   — isotropic diffusivity (diffusion branch)
      logit_pi — hybrid mix (sigmoid → π wave weight)

    Constructor args are **physical** values; stored as Softplus/exp pre-images
    so readable_theta() ≈ the requested numbers at init.
    """

    def __init__(
        self,
        principle: Principle = "hybrid",
        gamma: float = 0.5,
        eta: float = 0.5,
        omega: float = 2.0,
        c: float = 1.0,
        D: float = 1.0,
        pi: float = 0.5,
        n_channels: int = 30,
        hidden: int = 32,
    ):
        super().__init__()
        if principle not in {"diffusion", "damped_wave", "hybrid"}:
            raise ValueError(principle)
        self.principle = principle
        self.gamma = nn.Parameter(torch.tensor(_inv_softplus(gamma)))
        self.eta = nn.Parameter(torch.tensor(_inv_softplus(eta)))
        self.omega = nn.Parameter(torch.tensor(_inv_softplus(omega)))
        self.c = nn.Parameter(torch.tensor(_inv_softplus(c)))
        self.log_D = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(max(D, 1e-4))))))
        self.logit_pi = nn.Parameter(
            torch.tensor(float(torch.logit(torch.tensor(pi).clamp(1e-3, 1 - 1e-3))))
        )
        # Readout from probe field to channel residuals / depth projection
        self.surface_readout = nn.Sequential(
            nn.Conv1d(n_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, n_channels, kernel_size=1),
        )
        self.depth_head = nn.Sequential(
            nn.Linear(n_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def readable_theta(self) -> dict[str, float]:
        pi = float(torch.sigmoid(self.logit_pi).detach())
        return {
            "principle": self.principle,
            "gamma": float(F.softplus(self.gamma).detach()),
            "eta": float(F.softplus(self.eta).detach()),
            "omega": float(F.softplus(self.omega).detach()),
            "c": float(F.softplus(self.c).detach()),
            "D": float(torch.exp(self.log_D).detach()),
            "pi_wave": pi if self.principle == "hybrid" else (1.0 if self.principle == "damped_wave" else 0.0),
        }

    def green_amp(
        self,
        dist: torch.Tensor,
        lag: torch.Tensor,
    ) -> torch.Tensor:
        """dist, lag broadcastable → amplitude kernel values ≥0 causal."""
        gamma = F.softplus(self.gamma) + 1e-6
        eta = F.softplus(self.eta) + 1e-6
        omega = F.softplus(self.omega)
        c = F.softplus(self.c) + 1e-6
        D = torch.exp(self.log_D).clamp_min(1e-6)
        lag_c = lag.clamp_min(0.0)
        # diffusion isotropic 1-D-in-time / 2-D-in-space style envelope
        g_diff = torch.exp(-(dist ** 2) / (4.0 * D * lag_c.clamp_min(1e-3))) / (
            (4.0 * torch.pi * D * lag_c.clamp_min(1e-3)).sqrt() + 1e-6
        )
        g_diff = g_diff * torch.exp(-eta * lag_c)
        # damped wave
        travel = dist / c
        phase = torch.cos(omega * (lag_c - travel))
        g_wave = torch.exp(-gamma * dist) * torch.exp(-eta * lag_c) * phase
        g_wave = g_wave * (lag_c >= travel).to(g_wave.dtype)
        if self.principle == "diffusion":
            return g_diff
        if self.principle == "damped_wave":
            return g_wave
        pi = torch.sigmoid(self.logit_pi)
        return pi * g_wave + (1.0 - pi) * g_diff

    def propagate(
        self,
        stim: torch.Tensor,
        xyz: torch.Tensor,
        stim_xyz: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """
        stim: (B, T) known source amplitude at stim site
        xyz: (C, 3) electrode coords
        stim_xyz: (3,)
        returns field: (B, T, C)

        Uses vectorized causal conv over lags (still O(T^2 C) but no Python T-loop body).
        For long windows, downsample time inside the caller.
        """
        B, T = stim.shape
        C = xyz.shape[0]
        device = stim.device
        dist = torch.linalg.norm(xyz - stim_xyz.view(1, 3), dim=-1)  # (C,)
        # lags[i,j] = (i-j)*dt for j<=i else 0 unused
        idx = torch.arange(T, device=device)
        lag = (idx.view(T, 1) - idx.view(1, T)).clamp_min(0).to(stim.dtype) * dt  # (T,T)
        causal = (idx.view(T, 1) >= idx.view(1, T)).to(stim.dtype)
        # G[c,t,tau] expensive — compress: G[c, lag_idx]
        # Build G_mat[c, t, s] = green(dist[c], lag[t,s]) * causal
        # Memory: C*T*T — for T~100,C~30 OK (~3.6M)
        d = dist.view(C, 1, 1)
        lag3 = lag.view(1, T, T)
        G = self.green_amp(d, lag3) * causal.view(1, T, T)
        # field[b,t,c] = sum_s G[c,t,s] * stim[b,s] * dt
        field = torch.einsum("cts,bs->btc", G, stim) * dt
        return field

    def forward(
        self,
        stim: torch.Tensor,
        xyz: torch.Tensor,
        stim_xyz: torch.Tensor,
        dt: float,
        mask_obs: Optional[torch.Tensor] = None,
        y_obs: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        mask_obs: (C,) bool True = observed surface channels
        y_obs: (B, T, C) observed (unobserved channels ignored)
        """
        field = self.propagate(stim, xyz, stim_xyz, dt)  # (B,T,C)
        # optional data fidelity residual injection
        recon = field
        if y_obs is not None and mask_obs is not None:
            # replace observed channels with mild residual correction
            obs = mask_obs.to(field.dtype).view(1, 1, -1)
            corr = self.surface_readout((y_obs * obs).transpose(1, 2)).transpose(1, 2)
            recon = field + corr * obs
            # for unobserved, keep pure Green field
            recon = recon * (1.0 - obs) + (y_obs * obs + corr * obs)
            # cleaner: observed = y, unobserved = field (+corr from observed context)
            recon = field * (1.0 - obs) + y_obs * obs
            # add context correction only on missing
            recon = recon + corr * (1.0 - obs)
        depth_logit = self.depth_head(recon.mean(dim=1)).squeeze(-1)  # (B,)
        return {
            "field": field,
            "recon": recon,
            "depth_pred": depth_logit,
            "theta": self.readable_theta(),
        }


def sparse_recon_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mask_holdout: torch.Tensor,
) -> torch.Tensor:
    """mask_holdout True = evaluate channels (held-out)."""
    m = mask_holdout.to(recon.dtype).view(1, 1, -1)
    num = ((recon - target) ** 2 * m).sum()
    den = m.sum() * recon.shape[0] * recon.shape[1] + 1e-6
    return num / den
