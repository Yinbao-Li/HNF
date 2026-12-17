# -*- coding: utf-8 -*-
"""Mixture operator: agg = Σ_k α_k · agg(K_k)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.rollout import delayed_gather
from hnf.propagation_dynamics.compositional.gating import SoftmaxGate, build_gate
from hnf.propagation_dynamics.compositional.primitives import build_primitive_bank


class MixtureOperator(nn.Module):
    """K_real messages = Σ_k α_k K_k with shared local response.

    α_k are global (Phase-1); spatial α_k(x,t) can be added later without
    changing this interface.
    """

    def __init__(
        self,
        primitive_names: Sequence[str],
        gate_kind: str = "softmax",
        freeze_response: bool = True,
    ):
        super().__init__()
        names = list(primitive_names)
        if not names:
            raise ValueError("Need ≥1 primitive")
        self.names = names
        self.bank = build_primitive_bank(names)
        self.gate = build_gate(gate_kind, len(names))
        self.gate_kind = str(gate_kind)
        self.response = LocalResponse("affine")
        with torch.no_grad():
            self.response.w_self.fill_(0.0)
            self.response.w_nb.fill_(1.0)
            self.response.bias.zero_()
        if freeze_response:
            for p in self.response.parameters():
                p.requires_grad_(False)

    def mechanism_weights(self) -> torch.Tensor:
        return self.gate()

    def per_mech_drive(
        self,
        x: torch.Tensor,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return {name: agg_k} with agg_k shape (B,N,T)."""
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if dist_ij.ndim == 2:
            dist_ij = dist_ij.unsqueeze(0)
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        out = {}
        for name, prim in self.bank.items():
            amp, lag = prim(dist_ij, dt, None)
            # amp/lag: (B,N,N)
            delayed = delayed_gather(x, lag.long())
            msg = delayed * amp.unsqueeze(-1)
            out[name] = msg.sum(dim=1)
        return out

    def mixed_drive(
        self,
        x: torch.Tensor,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        drives = self.per_mech_drive(x, dist_ij, dt_sec)
        w = self.mechanism_weights() if weights is None else weights
        # align order to self.names
        stacked = torch.stack([drives[n] for n in self.names], dim=0)  # (K,B,N,T)
        while w.ndim < stacked.ndim:
            w = w.view(-1, *([1] * (stacked.ndim - 1)))
        agg = (w * stacked).sum(dim=0)
        return agg, self.mechanism_weights() if weights is None else weights, drives

    def predict_next(
        self,
        x: torch.Tensor,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        agg, w, drives = self.mixed_drive(x, dist_ij, dt_sec, weights=weights)
        pred_field = self.response(x, agg)
        return {
            "pred_next": pred_field[:, :, :-1],
            "target_next": x[:, :, 1:],
            "weights": w.detach() if torch.is_tensor(w) else w,
            "drives": drives,
            "agg": agg,
        }

    def freeze_mechanisms_(self) -> None:
        """Reinjection: freeze gate (+ optional primitive buffers already fixed)."""
        if hasattr(self.gate, "freeze_"):
            self.gate.freeze_()  # type: ignore[operator]
        else:
            for p in self.gate.parameters():
                p.requires_grad_(False)
