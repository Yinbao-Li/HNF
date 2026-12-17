# -*- coding: utf-8 -*-
"""Propagation deviation field α on station-graph edges."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeviationField(nn.Module):
    """Infer α_ij(t) ≥ 0 such that K_real = K_H ⊙ α.

    Modes:
      - ones: α ≡ 1
      - static / dynamic: free softplus field (v1)
      - residual: α = 1 + soft·tanh(f)  (v2; identifiable small deviation)
    """

    def __init__(
        self,
        mode: str = "residual",
        hidden: int = 64,
        time_kernel: int = 5,
        init_bias: float = 0.5413,  # softplus(0.5413) ≈ 1
        residual_scale: float = 1.0,
    ):
        super().__init__()
        if mode not in {"ones", "static", "dynamic", "residual"}:
            raise ValueError(f"Unknown deviation mode: {mode}")
        self.mode = mode
        self.init_bias = float(init_bias)
        self.hidden = int(hidden)
        self.residual_scale = float(residual_scale)

        if mode == "ones":
            return

        k = int(time_kernel) | 1
        self.temp = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=k, padding=k // 2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=k, padding=k // 2),
            nn.GELU(),
        )
        self.node_proj = nn.Linear(hidden + 2, hidden)
        out_dim = 1 if mode in {"static", "residual"} else hidden
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        if mode == "dynamic":
            self.node_time = nn.Conv1d(hidden, 1, kernel_size=1)
        # residual starts near 0 deviation
        if mode == "residual":
            nn.init.zeros_(self.edge_mlp[-1].weight)
            nn.init.zeros_(self.edge_mlp[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dist_src_km: torch.Tensor,
        station_mask: torch.Tensor,
        xy_km: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, t = x.shape
        eye = torch.eye(n, device=x.device, dtype=x.dtype).view(1, n, n, 1)
        pair = (station_mask.unsqueeze(-1) & station_mask.unsqueeze(-2)).unsqueeze(-1)
        pair_f = pair.to(dtype=x.dtype)

        if self.mode == "ones":
            alpha = torch.ones(b, n, n, t, device=x.device, dtype=x.dtype)
            return alpha * (1.0 - eye) * pair_f

        h = self.temp(x.reshape(b * n, 1, t)).reshape(b, n, self.hidden, t)
        h_pool = h.mean(dim=-1)
        src = dist_src_km.nan_to_num(0.0).unsqueeze(-1)
        energy = torch.log1p(x.pow(2).mean(dim=-1, keepdim=True))
        node = self.node_proj(torch.cat([h_pool, src, energy], dim=-1))
        node = node * station_mask.unsqueeze(-1).to(dtype=node.dtype)

        hi = node.unsqueeze(2).expand(b, n, n, self.hidden)
        hj = node.unsqueeze(1).expand(b, n, n, self.hidden)
        r = dist_ij_km.unsqueeze(-1)
        log_r = torch.log(r.clamp_min(1.0))
        di = dist_src_km.nan_to_num(0.0).unsqueeze(2)
        dj = dist_src_km.nan_to_num(0.0).unsqueeze(1)
        d_asym = (di - dj).unsqueeze(-1)
        edge_in = torch.cat([hi, hj, log_r, r / 100.0, d_asym / 100.0], dim=-1)
        edge_h = self.edge_mlp(edge_in)

        if self.mode == "residual":
            # α ∈ (1-s, 1+s), init ≈ 1
            delta = torch.tanh(edge_h) * self.residual_scale
            alpha = (1.0 + delta).clamp_min(1e-3) * (1.0 - eye) * pair_f
            return alpha.expand(b, n, n, t)

        if self.mode == "static":
            logits = edge_h + self.init_bias
            alpha = F.softplus(logits) * (1.0 - eye) * pair_f
            return alpha.expand(b, n, n, t)

        u = self.node_time(h.reshape(b * n, self.hidden, t)).reshape(b, n, t)
        base = edge_h.mean(dim=-1, keepdim=True)
        logits = base + u.unsqueeze(2) + u.unsqueeze(1) + self.init_bias
        alpha = F.softplus(logits) * (1.0 - eye) * pair_f
        return alpha
