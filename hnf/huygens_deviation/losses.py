# -*- coding: utf-8 -*-
"""Losses for Huygens deviation operator (prediction + prior + α constraints)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    """v3: weaker α prior so residual deviations can emerge; still regularized."""

    pred: float = 1.0
    alpha_tv_time: float = 1e-3
    alpha_tv_space: float = 1e-3
    alpha_sparse: float = 1e-3
    alpha_prior: float = 1e-3
    mask_self: bool = True


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    station_mask: torch.Tensor,
) -> torch.Tensor:
    """pred/target (B,N,T'), mask (B,N)."""
    m = station_mask.unsqueeze(-1).to(dtype=pred.dtype)
    diff2 = (pred - target).pow(2) * m
    denom = m.sum() * pred.size(-1)
    return diff2.sum() / denom.clamp_min(1.0)


def alpha_regularizers(
    alpha: torch.Tensor,
    station_mask: torch.Tensor,
    weights: LossWeights,
) -> dict[str, torch.Tensor]:
    """α: (B,N,N,T)."""
    m = station_mask
    pair = (m.unsqueeze(-1) & m.unsqueeze(-2)).unsqueeze(-1).to(dtype=alpha.dtype)
    a = alpha * pair
    n = alpha.size(1)
    eye = torch.eye(n, device=alpha.device, dtype=alpha.dtype).view(1, n, n, 1)
    a = a * (1.0 - eye)

    out: dict[str, torch.Tensor] = {}
    # Time total variation
    if alpha.size(-1) > 1:
        tv_t = (a[..., 1:] - a[..., :-1]).abs().sum() / pair.sum().clamp_min(1.0)
    else:
        tv_t = a.new_zeros(())
    out["alpha_tv_time"] = tv_t

    # Spatial smoothness on edges sharing a node (simple L1 to mean α)
    mean_a = a.sum(dim=(1, 2), keepdim=True) / pair.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    tv_s = (a - mean_a).abs().sum() / pair.sum().clamp_min(1.0)
    out["alpha_tv_space"] = tv_s

    # Sparsity on |α - 1|
    out["alpha_sparse"] = (a - 1.0).abs().sum() / pair.sum().clamp_min(1.0)

    # Soft prior toward 1
    out["alpha_prior"] = (a - 1.0).pow(2).sum() / pair.sum().clamp_min(1.0)
    return out


def total_loss(
    pred_next: torch.Tensor,
    target_next: torch.Tensor,
    alpha: torch.Tensor,
    station_mask: torch.Tensor,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    w = weights or LossWeights()
    pred_l = masked_mse(pred_next, target_next, station_mask)
    regs = alpha_regularizers(alpha, station_mask, w)
    loss = w.pred * pred_l
    loss = loss + w.alpha_tv_time * regs["alpha_tv_time"]
    loss = loss + w.alpha_tv_space * regs["alpha_tv_space"]
    loss = loss + w.alpha_sparse * regs["alpha_sparse"]
    loss = loss + w.alpha_prior * regs["alpha_prior"]
    stats = {
        "loss": float(loss.detach().cpu()),
        "pred_mse": float(pred_l.detach().cpu()),
        **{k: float(v.detach().cpu()) for k, v in regs.items()},
    }
    return loss, stats
