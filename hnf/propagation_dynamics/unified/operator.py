# -*- coding: utf-8 -*-
"""Unified local state-transition operator P(X; G, Θ, α)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.rollout import delayed_gather
from hnf.propagation_dynamics.unified.kernel import UnifiedInteractionKernel
from hnf.propagation_dynamics.unified.mechanism_coords import MechanismTheta, named_theta


class UnifiedOperator(nn.Module):
    """Local propagation as one computational primitive.

    Components (decoupled for extension):
      - state X: (B,N,T) or (N,T)
      - geometry G: dist_ij, dt, optional station_mask / p_rel
      - interaction kernel A(G;Θ)
      - temporal response τ(G;Θ)
      - mechanism deviation α (see alpha_coords)
      - local update R(state, agg)

    Future primitives (reaction, advection, damped-wave) should extend
    MechanismTheta + kernel terms — not fork this class.
    """

    def __init__(
        self,
        theta: MechanismTheta | None = None,
        *,
        response: LocalResponse | None = None,
        freeze_response: bool = True,
        self_loop: bool = False,
    ):
        super().__init__()
        self.theta = (theta or MechanismTheta()).clamp()
        self.kernel = UnifiedInteractionKernel(self.theta, self_loop=self_loop)
        self.response = response if response is not None else LocalResponse("affine")
        with torch.no_grad():
            self.response.w_self.fill_(0.0)
            self.response.w_nb.fill_(1.0)
            self.response.bias.zero_()
        if freeze_response:
            for p in self.response.parameters():
                p.requires_grad_(False)

    def set_theta(self, theta: MechanismTheta) -> None:
        self.theta = theta.clamp()
        self.kernel.set_theta(self.theta)

    @classmethod
    def from_named(cls, name: str, **overrides: Any) -> "UnifiedOperator":
        return cls(named_theta(name, **overrides))

    def interaction(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kernel(dist_ij, dt_sec, station_mask, p_rel_sec, theta=theta)

    def aggregate(
        self,
        x: torch.Tensor,
        amp: torch.Tensor,
        lag: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Σ_i (α⊙A)_ij · x_i(t−τ_ij) → (B,N,T)."""
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if amp.ndim == 2:
            amp = amp.unsqueeze(0)
        if lag.ndim == 2:
            lag = lag.unsqueeze(0)
        delayed = delayed_gather(x, lag.long())
        a = amp
        if alpha is not None:
            if alpha.ndim == 2:
                alpha = alpha.unsqueeze(0)
            if alpha.ndim == 3:
                a = a * alpha
            elif alpha.ndim == 4:
                delayed = delayed * alpha
                a = amp
            else:
                raise ValueError(f"bad alpha shape {tuple(alpha.shape)}")
        msg = delayed * a.unsqueeze(-1)
        return msg.sum(dim=1)

    def predict_next(
        self,
        x: torch.Tensor,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        *,
        alpha: torch.Tensor | None = None,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        theta: MechanismTheta | None = None,
    ) -> dict[str, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        amp, lag = self.interaction(
            dist_ij if dist_ij.ndim == 3 else dist_ij.unsqueeze(0),
            dt_sec,
            station_mask,
            p_rel_sec,
            theta=theta,
        )
        agg = self.aggregate(x, amp, lag, alpha=alpha)
        pred_field = self.response(x, agg)
        return {
            "pred_next": pred_field[:, :, :-1],
            "target_next": x[:, :, 1:],
            "amp": amp,
            "lag": lag,
            "agg": agg,
            "theta": (theta or self.theta).to_dict(),
        }

    def probe_mse(
        self,
        x: torch.Tensor,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        out = self.predict_next(x, dist_ij, dt_sec, **kwargs)
        n = out["pred_next"].size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=out["pred_next"].device)
        return masked_mse(out["pred_next"], out["target_next"], mask)
