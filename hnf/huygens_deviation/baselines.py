# -*- coding: utf-8 -*-
"""Baselines that do not expose a Huygens deviation field."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityPersistBaseline(nn.Module):
    """ŝ(t+1) = s(t) (persistence)."""

    def forward(self, x: torch.Tensor, station_mask: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-1]


class LinearGraphBaseline(nn.Module):
    """Learnable free adjacency (no K_H structure) + delayed optional none."""

    def __init__(self, max_n: int = 16):
        super().__init__()
        self.max_n = max_n
        self.logit_adj = nn.Parameter(torch.zeros(max_n, max_n))
        self.w_self = nn.Parameter(torch.tensor(0.5))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, station_mask: torch.Tensor) -> torch.Tensor:
        b, n, t = x.shape
        adj = F.softplus(self.logit_adj[:n, :n])
        eye = torch.eye(n, device=x.device, dtype=x.dtype)
        adj = adj * (1.0 - eye)
        # Instantaneous mixing (no delay) — deliberately weaker physics.
        # x: (B,N,T) → agg_j = sum_i A_ij x_i
        agg = torch.einsum("ij,bit->bjt", adj, x)
        pred = F.softplus(self.w_self * x + agg + self.bias)
        m = station_mask.unsqueeze(-1).to(dtype=pred.dtype)
        return (pred * m)[:, :, :-1]


class ConvSpatioTemporalBaseline(nn.Module):
    """Small black-box Conv over stations×time (stations padded / fixed order)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, station_mask: torch.Tensor) -> torch.Tensor:
        # (B,1,N,T)
        y = self.net(x.unsqueeze(1)).squeeze(1)
        y = F.softplus(y)
        m = station_mask.unsqueeze(-1).to(dtype=y.dtype)
        return (y * m)[:, :, :-1]
