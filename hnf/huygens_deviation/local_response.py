# -*- coding: utf-8 -*-
"""Local response after neighborhood aggregation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalResponse(nn.Module):
    """Map aggregated neighbor drive + self state → next local state.

    r_i = softplus( w_self * s_i + w_nb * agg_i + b )
    Optional small MLP for mild nonlinearity while staying interpretable.
    """

    def __init__(self, mode: str = "affine", hidden: int = 16):
        super().__init__()
        if mode not in {"affine", "mlp"}:
            raise ValueError(f"Unknown response mode: {mode}")
        self.mode = mode
        if mode == "affine":
            self.w_self = nn.Parameter(torch.tensor(0.5))
            self.w_nb = nn.Parameter(torch.tensor(1.0))
            self.bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.mlp = nn.Sequential(
                nn.Linear(2, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )

    def forward(self, state: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state, agg: (..., T) or broadcastable
        """
        if self.mode == "affine":
            return F.softplus(self.w_self * state + self.w_nb * agg + self.bias)
        x = torch.stack([state, agg], dim=-1)
        return F.softplus(self.mlp(x).squeeze(-1))
