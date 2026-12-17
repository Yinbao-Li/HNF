# -*- coding: utf-8 -*-
"""Kalman measurement update for the coarse wavefield.

The Huygens layer is the predict step (h_pred); the encoder feature at the same
time bin is the observation y. With a scalar observation-noise variance R(t)
inferred from y and a per-group prior variance P(t) that follows the Riccati
recursion

    P⁺_t   = P⁻_t R_t / (P⁻_t + R_t)
    P⁻_t+1 = a² P⁺_t + q

the update is h = h_pred + K ⊙ (y − h_pred), K = P⁻/(P⁻ + R). One Riccati step is
the Möbius map P ↦ ((a²R+q)P + qR)/(P + R); on GPU the recursion runs as one fused
Triton kernel (hnf.riccati_triton), elsewhere as a log-depth scan over 2×2 matrix products.

mode="gate" keeps the same R(t) head and parameter count but drops the Riccati
dynamics: K = σ(β_g − log R_t).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf import riccati_triton


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


def riccati_prior(r: torch.Tensor, a: torch.Tensor, q: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
    """Prior variance P⁻_t for every t. r: (B, T, G); a, q, p0: (G,). Returns (B, T, G)."""
    if riccati_triton.can_use(r):
        return riccati_triton.riccati_prior_fused(r, a, q, p0)
    return riccati_prior_scan(r, a, q, p0)


def riccati_prior_scan(r: torch.Tensor, a: torch.Tensor, q: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
    b, t, g = r.shape
    m = torch.empty(b, t, g, 2, 2, device=r.device, dtype=r.dtype)
    m[..., 0, 0] = a * a * r + q
    m[..., 0, 1] = q * r
    m[..., 1, 0] = 1.0
    m[..., 1, 1] = r
    # inclusive scan C_t = M_t ··· M_0; Möbius maps are scale-invariant so each product is renormalised
    c = m / m.abs().sum((-1, -2), keepdim=True)
    d = 1
    while d < t:
        nxt = c.clone()
        nxt[:, d:] = c[:, d:] @ c[:, :-d]
        c = nxt / nxt.abs().sum((-1, -2), keepdim=True)
        d *= 2
    p0 = p0.view(1, 1, g).expand(b, 1, g)
    prev = c[:, :-1]
    p_rest = (prev[..., 0, 0] * p0 + prev[..., 0, 1]) / (prev[..., 1, 0] * p0 + prev[..., 1, 1])
    return torch.cat([p0, p_rest], dim=1)


class KalmanUpdate(nn.Module):
    def __init__(self, dim: int, groups: int = 8, mode: str = "kalman", init_gain: float = 0.04):
        super().__init__()
        if mode not in {"kalman", "gate"}:
            raise ValueError(f"mode must be kalman|gate, got {mode}")
        if dim % groups != 0:
            raise ValueError(f"dim={dim} not divisible by groups={groups}")
        self.mode = mode
        self.groups = int(groups)
        self.dim = int(dim)
        self.obs_norm = nn.LayerNorm(dim)
        self.r_norm = nn.LayerNorm(dim)
        self.r_head = nn.Linear(dim, 1)
        nn.init.normal_(self.r_head.weight, std=1e-3)
        nn.init.zeros_(self.r_head.bias)
        r0 = math.log(2.0)
        if mode == "kalman":
            # per-group observation-noise scale c_g (R_g = R/c_g), decay a, process noise q, initial P
            q0, a0 = 0.1, 0.95
            p_ss = q0 / (1 - a0 * a0)
            c0 = init_gain / (1 - init_gain) * r0 / p_ss
            self.c_raw = nn.Parameter(torch.full((groups,), _inv_softplus(c0)))
            self.a_raw = nn.Parameter(torch.full((groups,), math.log(a0 / (1 - a0))))
            self.q_raw = nn.Parameter(torch.full((groups,), _inv_softplus(q0)))
            self.p0_raw = nn.Parameter(torch.full((groups,), _inv_softplus(p_ss)))
        else:
            beta0 = math.log(init_gain / (1 - init_gain)) + math.log(r0)
            self.beta = nn.Parameter(torch.full((groups,), beta0))
        self._cache: dict[str, torch.Tensor] = {}

    def prepare(self, obs: torch.Tensor) -> None:
        """Compute y, R(t), gain K(t) from the observation features obs (B, T, D)."""
        with torch.amp.autocast(device_type="cuda" if obs.is_cuda else "cpu", enabled=False):
            o = obs.float()
            y = self.obs_norm(o)
            r = F.softplus(self.r_head(self.r_norm(o))) + 1e-3  # (B, T, 1)
            if self.mode == "kalman":
                c = F.softplus(self.c_raw) + 1e-4
                rg = r / c                                       # (B, T, G)
                p = riccati_prior(
                    rg,
                    torch.sigmoid(self.a_raw),
                    F.softplus(self.q_raw) + 1e-4,
                    F.softplus(self.p0_raw) + 1e-4,
                )
                k = p / (p + rg)
                s = p + rg
            else:
                k = torch.sigmoid(self.beta - torch.log(r))      # (B, T, G)
                p = s = None
        self._cache = {"y": y, "r": r.squeeze(-1), "k": k}
        if p is not None:
            self._cache["p"] = p
            self._cache["s"] = s

    def forward(self, h_pred: torch.Tensor) -> torch.Tensor:
        y, k = self._cache["y"], self._cache["k"]
        b, t, d = h_pred.shape
        hp = h_pred.float().view(b, t, self.groups, d // self.groups)
        nu = y.view_as(hp) - hp
        out = torch.addcmul(hp, k.unsqueeze(-1), nu).view(b, t, d)
        with torch.no_grad():
            nis = nu.pow(2).mean(-1)
            if "s" in self._cache:
                nis = nis / self._cache["s"]
            self._cache["nis"] = nis.mean(-1)
        return out.to(h_pred.dtype)

    def readouts(self) -> dict[str, torch.Tensor]:
        out = {"kal_R": self._cache["r"], "kal_K": self._cache["k"].mean(-1), "kal_nis": self._cache["nis"]}
        if "p" in self._cache:
            out["kal_P"] = self._cache["p"].mean(-1)
        return out
