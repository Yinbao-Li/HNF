# -*- coding: utf-8 -*-
"""Distance-structured α invert under a pluggable PropagationPrior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.rollout import RolloutPredictor
from hnf.propagation_dynamics.priors import PriorKind, build_prior


@dataclass
class RegimeInvertConfig:
    steps: int = 200
    lr: float = 5e-2
    alpha_prior: float = 1e-2
    freeze_self: bool = True
    freeze_response: bool = True
    horizon: int = 5
    context_frac: float = 0.5
    next_step_weight: float = 0.5
    # prior hyperparams (matched budget across regimes — not tuned per regime here)
    gamma: float = 2.0
    wave_speed: float = 2.0
    diffusivity: float = 0.05
    diff_time: float = 1.0
    length_scale: float = 0.05
    wave_lag_mode: str = "geometry"  # only used by wave prior
    # Phase-B reinjection (frozen RDG inside graph_diffusion_rdg)
    rdg_b0: float = 0.5413
    rdg_b1: float = 0.0
    rdg_b2: float = 0.0


class RegimeDistanceInverter(nn.Module):
    """α_ij = softplus(b0 + b1 r̂ + b2 r̂²) on top of K_prior(kind)."""

    def __init__(self, prior_kind: PriorKind | str, cfg: RegimeInvertConfig | None = None):
        super().__init__()
        self.cfg = cfg or RegimeInvertConfig()
        self.prior_kind = str(prior_kind)
        self.b0 = nn.Parameter(torch.tensor(0.5413))
        self.b1 = nn.Parameter(torch.tensor(0.0))
        self.b2 = nn.Parameter(torch.tensor(0.0))
        self.prior = build_prior(
            self.prior_kind,
            gamma=self.cfg.gamma,
            wave_speed=self.cfg.wave_speed,
            diffusivity=self.cfg.diffusivity,
            diff_time=self.cfg.diff_time,
            length_scale=self.cfg.length_scale,
            rdg_b0=self.cfg.rdg_b0,
            rdg_b1=self.cfg.rdg_b1,
            rdg_b2=self.cfg.rdg_b2,
        )
        self.response = LocalResponse("affine")
        with torch.no_grad():
            self.response.w_self.fill_(0.0 if self.cfg.freeze_self else 0.5)
            self.response.w_nb.fill_(1.0)
        if self.cfg.freeze_self:
            self.response.w_self.requires_grad_(False)
        if self.cfg.freeze_response:
            for p in self.response.parameters():
                p.requires_grad_(False)
        self.rollout = RolloutPredictor(self.prior, self.response)

    def load_response(self, state: dict) -> None:
        self.response.load_state_dict(state)
        if self.cfg.freeze_self:
            with torch.no_grad():
                self.response.w_self.fill_(0.0)
            self.response.w_self.requires_grad_(False)
        if self.cfg.freeze_response:
            for p in self.response.parameters():
                p.requires_grad_(False)

    def alpha_matrix(self, dist_ij_km: torch.Tensor) -> torch.Tensor:
        n = dist_ij_km.size(0)
        eye = torch.eye(n, device=dist_ij_km.device, dtype=torch.bool)
        off = dist_ij_km[~eye]
        mean = off.mean().clamp_min(1e-6)
        r = dist_ij_km / mean
        a = F.softplus(self.b0 + self.b1 * r + self.b2 * r * r)
        return a * (~eye).to(dtype=a.dtype)

    def _lag_mode(self) -> str:
        if self.prior_kind in {"wave", "huygens"}:
            return self.cfg.wave_lag_mode
        return "zero"  # ignored by non-wave priors; wave uses geometry

    def _pred_loss(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor,
        dist: torch.Tensor,
        dt: torch.Tensor,
        mask: torch.Tensor,
        p_rel_sec: torch.Tensor,
    ) -> torch.Tensor:
        horizon = int(self.cfg.horizon)
        lag_mode = self.cfg.wave_lag_mode if self.prior_kind in {"wave", "huygens"} else "geometry"
        out = self.rollout(
            x,
            alpha,
            dist,
            dt,
            mask,
            p_rel_sec=p_rel_sec,
            lag_mode=lag_mode,
            context_len=max(1, int(x.size(-1) * self.cfg.context_frac)) if horizon > 0 else None,
            horizon=horizon if horizon > 0 else None,
        )
        loss = masked_mse(out["pred_next"], out["target_next"], mask)
        if horizon > 0 and "rollout" in out and out["rollout"].numel() > 0:
            ctx = max(1, int(x.size(-1) * self.cfg.context_frac))
            h = out["rollout"].size(-1)
            roll_l = masked_mse(out["rollout"], x[:, :, ctx : ctx + h], mask)
            w = float(self.cfg.next_step_weight)
            loss = w * loss + (1.0 - w) * roll_l
        return loss

    def invert_event(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
    ) -> dict[str, Any]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0) if dist_ij_km.ndim == 2 else dist_ij_km
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        n = x.size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        dij = dist_ij_km if dist_ij_km.ndim == 2 else dist[0]
        p_b = p_rel_sec.unsqueeze(0) if p_rel_sec.ndim == 1 else p_rel_sec
        params = [self.b0, self.b1, self.b2]
        if not self.cfg.freeze_response:
            params += [p for p in self.response.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.cfg.lr)
        for _ in range(self.cfg.steps):
            opt.zero_grad(set_to_none=True)
            a2d = self.alpha_matrix(dij)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            pred_l = self._pred_loss(x, alpha, dist, dt, mask, p_b)
            loss = pred_l + self.cfg.alpha_prior * (a2d - 1.0).pow(2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a_final = self.alpha_matrix(dij)
            alpha = a_final.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            # also export prior amp/lag for interpretability
            amp, lag = self.prior(
                dist,
                dt,
                mask,
                p_rel_sec=p_b,
                lag_mode=self.cfg.wave_lag_mode if self.prior_kind in {"wave", "huygens"} else "geometry",
            )
            mse = float(self._pred_loss(x, alpha, dist, dt, mask, p_b).cpu())
        return {
            "alpha": a_final.detach(),
            "pred_mse": mse,
            "alpha_dev": float((a_final - 1.0).abs().mean().cpu()),
            "b0": float(self.b0.detach().cpu()),
            "b1": float(self.b1.detach().cpu()),
            "b2": float(self.b2.detach().cpu()),
            "prior_amp": amp.detach(),
            "prior_lag": lag.detach(),
            "prior_kind": self.prior_kind,
        }

    @torch.no_grad()
    def eval_with_alpha(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
        alpha_2d: torch.Tensor,
    ) -> float:
        """Evaluate probe loss with a frozen α (counterfactual; no refit)."""
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0) if dist_ij_km.ndim == 2 else dist_ij_km
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        n = x.size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        p_b = p_rel_sec.unsqueeze(0) if p_rel_sec.ndim == 1 else p_rel_sec
        alpha = alpha_2d.to(device=x.device, dtype=x.dtype)
        if alpha.ndim == 2:
            alpha = alpha.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
        return float(self._pred_loss(x, alpha, dist, dt, mask, p_b).cpu())


def fit_shared_response(
    samples: list[dict],
    prior_kind: str,
    cfg: RegimeInvertConfig,
    device: torch.device,
    steps: int = 400,
) -> dict:
    """Shared LocalResponse under α≡1 for one prior kind (fair across epochs)."""
    prior = build_prior(
        prior_kind,
        gamma=cfg.gamma,
        wave_speed=cfg.wave_speed,
        diffusivity=cfg.diffusivity,
        diff_time=cfg.diff_time,
        length_scale=cfg.length_scale,
        rdg_b0=cfg.rdg_b0,
        rdg_b1=cfg.rdg_b1,
        rdg_b2=cfg.rdg_b2,
    )
    response = LocalResponse("affine").to(device)
    with torch.no_grad():
        response.w_self.fill_(0.0)
        response.w_nb.fill_(1.0)
    response.w_self.requires_grad_(False)
    rollout = RolloutPredictor(prior, response)
    opt = torch.optim.Adam([p for p in response.parameters() if p.requires_grad], lr=cfg.lr)
    horizon = int(cfg.horizon)
    lag_mode = cfg.wave_lag_mode if prior_kind in {"wave", "huygens"} else "geometry"
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        total = None
        for sample in samples:
            x = sample["x"].to(device)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            n = x.size(1)
            dist = sample["dist_ij_km"].to(device).unsqueeze(0)
            dt = sample["dt_sec"].to(device).view(1)
            p = sample["p_rel_sec"].to(device).unsqueeze(0)
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            eye = torch.eye(n, device=device, dtype=x.dtype)
            a2d = torch.ones(n, n, device=device) * (1.0 - eye)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = rollout(
                x,
                alpha,
                dist,
                dt,
                mask,
                p_rel_sec=p,
                lag_mode=lag_mode,
                context_len=max(1, int(x.size(-1) * cfg.context_frac)) if horizon > 0 else None,
                horizon=horizon if horizon > 0 else None,
            )
            loss = masked_mse(out["pred_next"], out["target_next"], mask)
            if horizon > 0 and "rollout" in out and out["rollout"].numel() > 0:
                ctx = max(1, int(x.size(-1) * cfg.context_frac))
                h = out["rollout"].size(-1)
                roll_l = masked_mse(out["rollout"], x[:, :, ctx : ctx + h], mask)
                w = float(cfg.next_step_weight)
                loss = w * loss + (1.0 - w) * roll_l
            total = loss if total is None else total + loss
        assert total is not None
        (total / max(len(samples), 1)).backward()
        opt.step()
    with torch.no_grad():
        response.w_nb.clamp_(0.05, 3.0)
        if hasattr(response, "bias"):
            response.bias.clamp_(-2.0, 2.0)
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in response.state_dict().items()},
        "w_nb": float(response.w_nb.detach().cpu()),
    }
