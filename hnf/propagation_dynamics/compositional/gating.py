# -*- coding: utf-8 -*-
"""Mechanism weight / gating modules (softmax vs unconstrained linear)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedGate(nn.Module):
    """Single-regime: α≡1 (no free scale that would confound MSE)."""

    def __init__(self, n_mech: int = 1):
        super().__init__()
        if n_mech != 1:
            raise ValueError("FixedGate only for n_mech=1")
        self.register_buffer("w", torch.ones(1))

    def forward(self) -> torch.Tensor:
        return self.w

    def freeze_(self) -> None:
        return


class SoftmaxGate(nn.Module):
    """Nonnegative normalized weights: α = softmax(logits)."""

    def __init__(self, n_mech: int, init: str = "uniform"):
        super().__init__()
        if init == "uniform":
            logits = torch.zeros(n_mech)
        elif init == "first":
            logits = torch.full((n_mech,), -2.0)
            logits[0] = 2.0
        else:
            logits = torch.randn(n_mech) * 0.01
        self.logits = nn.Parameter(logits)

    def forward(self) -> torch.Tensor:
        return F.softmax(self.logits, dim=0)

    def freeze_(self) -> None:
        self.logits.requires_grad_(False)


class LinearMixtureGate(nn.Module):
    """Unconstrained ablation: w = softplus(raw); optionally L1-normalize.

    Not forced to sum to 1 unless normalize=True — tests gating dependence.
    """

    def __init__(self, n_mech: int, normalize: bool = False):
        super().__init__()
        self.normalize = bool(normalize)
        self.raw = nn.Parameter(torch.zeros(n_mech))

    def forward(self) -> torch.Tensor:
        w = F.softplus(self.raw) + 1e-6
        if self.normalize:
            w = w / w.sum().clamp_min(1e-6)
        return w

    def freeze_(self) -> None:
        self.raw.requires_grad_(False)


def build_gate(kind: str, n_mech: int) -> nn.Module:
    """Build gate. For n_mech=1 always FixedGate(1) — free scale is not a mechanism."""
    if int(n_mech) == 1:
        return FixedGate(1)
    k = str(kind).lower()
    if k in {"softmax", "gate", "normalized"}:
        return SoftmaxGate(n_mech)
    if k in {"linear", "unconstrained", "softplus"}:
        return LinearMixtureGate(n_mech, normalize=False)
    if k in {"linear_norm", "softplus_norm"}:
        return LinearMixtureGate(n_mech, normalize=True)
    raise ValueError(f"Unknown gate kind: {kind}")
