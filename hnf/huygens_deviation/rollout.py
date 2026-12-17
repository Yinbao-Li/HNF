# -*- coding: utf-8 -*-
"""Causal delayed message-passing rollout under K_H ⊙ α."""

from __future__ import annotations

import torch
import torch.nn as nn

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.prior_kernel import HuygensPriorKernel


def delayed_gather(x: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    """Gather x[..., i, t - lag[i,j]] for all j → shape (..., N, N, T).

    Args:
        x: (B, N, T)
        lag: (B, N, N) long
    Returns:
        delayed: (B, N, N, T) where delayed[b,i,j,t] = x[b,i, t-lag[b,i,j]] (0 if <0)
    """
    b, n, t = x.shape
    # Clamp lag into [0, T]
    lag_c = lag.clamp(0, t)
    # Build indices: for each (i,j,t) → source time
    time_idx = torch.arange(t, device=x.device).view(1, 1, 1, t)  # (1,1,1,T)
    src_t = time_idx - lag_c.unsqueeze(-1)  # (B,N,N,T)
    valid = src_t >= 0
    src_t = src_t.clamp_min(0)

    # x_exp[b,i,j,t] = x[b,i,t] then gather last dim
    x_i = x.unsqueeze(2).expand(b, n, n, t)  # source station i over time
    gathered = torch.gather(x_i, dim=-1, index=src_t)
    return gathered * valid.to(dtype=x.dtype)


class RolloutPredictor(nn.Module):
    """One-step / multi-step predictor: s(t) → ŝ(t+1) via delayed K_H⊙α."""

    def __init__(
        self,
        prior: HuygensPriorKernel,
        response: LocalResponse | None = None,
        teacher_forcing: bool = True,
    ):
        super().__init__()
        self.prior = prior
        self.response = response if response is not None else LocalResponse("affine")
        self.teacher_forcing = bool(teacher_forcing)

    def step_drive(
        self,
        state: torch.Tensor,
        alpha: torch.Tensor,
        amp: torch.Tensor,
        lag: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            state: (B,N,T)
            alpha: (B,N,N,T)
            amp: (B,N,N)
            lag: (B,N,N)
        Returns:
            agg: (B,N,T) neighbor drive at each t (using sources at t-lag)
        """
        delayed = delayed_gather(state, lag)  # (B,N_src,N_dst,T) wait: we defined as [b,i,j,t]=x[b,i,t-lag_ij]
        # Message i→j: amp_ij * alpha_ij(t) * s_i(t - lag_ij)
        # amp is (B,N,N) with [i,j]
        msg = delayed * alpha * amp.unsqueeze(-1)
        # Aggregate over sources i for each destination j
        agg = msg.sum(dim=1)  # (B, N_dst, T)
        return agg

    def forward(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor,
        context_len: int | None = None,
        horizon: int | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> dict[str, torch.Tensor]:
        """
        Teacher-forced next-step prediction over the full window, plus optional
        free rollout from context_len for horizon steps.
        """
        amp, lag = self.prior(
            dist_ij_km,
            dt_sec,
            station_mask,
            p_rel_sec=p_rel_sec,
            lag_mode=lag_mode,
        )
        if alpha.size(-1) == 1:
            alpha = alpha.expand(-1, -1, -1, x.size(-1))

        agg = self.step_drive(x, alpha, amp, lag)
        pred_same_t = self.response(x, agg)
        pred_next = pred_same_t[:, :, :-1]
        target_next = x[:, :, 1:]

        out: dict[str, torch.Tensor] = {
            "pred_next": pred_next,
            "target_next": target_next,
            "amp": amp,
            "lag": lag,
            "agg": agg,
            "alpha": alpha,
            "pred_field": pred_same_t,
        }

        if context_len is not None and horizon is not None and horizon > 0:
            out["rollout"] = self.free_rollout(
                x, alpha, amp, lag, station_mask, context_len, horizon
            )
        return out

    def free_rollout(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor,
        amp: torch.Tensor,
        lag: torch.Tensor,
        station_mask: torch.Tensor,
        context_len: int,
        horizon: int,
    ) -> torch.Tensor:
        """Autoregressive rollout starting after context_len-1."""
        b, n, t = x.shape
        ctx = max(1, min(int(context_len), t))
        # Working buffer: copy context, then generate
        buf = x.clone()
        preds = []
        for h in range(horizon):
            t_cur = ctx - 1 + h
            if t_cur >= t - 1:
                break
            # Use buffer up to t_cur inclusive to form drive at t_cur
            # Recompute agg only needs history; for simplicity recompute full then index
            agg = self.step_drive(buf, alpha, amp, lag)
            nxt = self.response(buf[:, :, t_cur], agg[:, :, t_cur])
            nxt = nxt * station_mask.to(dtype=nxt.dtype)
            # Prevent free-rollout blow-up (softplus + unnormalized drive)
            cap = (x.amax(dim=-1) * 10.0).clamp_min(1.0)  # (B,N)
            nxt = torch.minimum(nxt, cap)
            nxt = torch.nan_to_num(nxt, nan=0.0, posinf=0.0, neginf=0.0)
            nxt = torch.minimum(nxt, cap)
            write_t = t_cur + 1
            buf = buf.clone()
            buf[:, :, write_t] = nxt
            preds.append(nxt)
        if not preds:
            return buf.new_zeros(b, n, 0)
        return torch.stack(preds, dim=-1)

    def counterfactual_rollout(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor,
        alpha_edit: torch.Tensor,
        context_len: int,
        horizon: int,
    ) -> dict[str, torch.Tensor]:
        """Compare factual vs edited-α free rollouts (same context)."""
        amp, lag = self.prior(dist_ij_km, dt_sec, station_mask)
        if alpha.size(-1) == 1:
            alpha = alpha.expand(-1, -1, -1, x.size(-1))
        if alpha_edit.size(-1) == 1:
            alpha_edit = alpha_edit.expand(-1, -1, -1, x.size(-1))
        fact = self.free_rollout(x, alpha, amp, lag, station_mask, context_len, horizon)
        cf = self.free_rollout(x, alpha_edit, amp, lag, station_mask, context_len, horizon)
        return {"factual": fact, "counterfactual": cf, "delta": cf - fact}
