# -*- coding: utf-8 -*-
"""Per-event inversion of static edge field α under fixed K_H.

This is the v5 scientific setting: α is an event-wise inverse parameter,
not the output of a shared waveform encoder. Response affine weights are
shared across events (or jointly fit); α_ij is optimized per event.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.prior_kernel import HuygensPriorKernel
from hnf.huygens_deviation.rollout import RolloutPredictor


@dataclass
class EventInvertConfig:
    steps: int = 200
    lr: float = 5e-2
    alpha_prior: float = 1e-2
    tt_align: float = 0.0
    wave_speed_km_s: float = 6.0
    gamma: float = 1e-4
    init_logit: float = 0.5413
    lag_mode: str = "geometry"
    tt_fit_mode: str = "none"  # none | corr | mse
    # Huygens-faithful: prediction must use neighbor secondary-source drive.
    # If True, freeze w_self=0 so local autoregression cannot bypass K_H⊙α.
    freeze_self: bool = False
    init_w_self: float = 0.5
    init_w_nb: float = 1.0
    # v4: multi-step free-rollout probe (0 ⇒ teacher-forced next-step only)
    horizon: int = 0
    context_frac: float = 0.5
    next_step_weight: float = 0.5
    freeze_response: bool = False


class EventAlphaInverter(nn.Module):
    """Optimize logit_α ∈ R^{N×N} for one event (batched B=1 or small B)."""

    def __init__(self, n: int, cfg: EventInvertConfig | None = None):
        super().__init__()
        self.cfg = cfg or EventInvertConfig()
        self.logit_alpha = nn.Parameter(
            torch.full((n, n), float(self.cfg.init_logit), dtype=torch.float32)
        )
        self.prior = HuygensPriorKernel(
            gamma=self.cfg.gamma, wave_speed_km_s=self.cfg.wave_speed_km_s
        )
        self.response = LocalResponse("affine")
        with torch.no_grad():
            self.response.w_self.fill_(float(self.cfg.init_w_self))
            self.response.w_nb.fill_(float(self.cfg.init_w_nb))
        if self.cfg.freeze_self:
            with torch.no_grad():
                self.response.w_self.fill_(0.0)
            self.response.w_self.requires_grad_(False)
        self.rollout = RolloutPredictor(self.prior, self.response)

    def alpha_matrix(self) -> torch.Tensor:
        n = self.logit_alpha.size(0)
        a = F.softplus(self.logit_alpha)
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        return a * (1.0 - eye)

    def tt_align_loss(
        self,
        alpha: torch.Tensor,
        dist_ij_km: torch.Tensor,
        p_rel_sec: torch.Tensor,
        edge_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """TT supervision on selected edges (corr or mse per cfg.tt_fit_mode)."""
        mode = self.cfg.tt_fit_mode
        if mode == "none" or self.cfg.tt_align <= 0:
            return alpha.new_zeros(())
        n = alpha.size(0)
        p = p_rel_sec
        if not torch.isfinite(p).all():
            return alpha.new_zeros(())
        c = max(self.cfg.wave_speed_km_s, 1e-3)
        dp = p.unsqueeze(0) - p.unsqueeze(1)  # [i,j]=p[j]-p[i]
        resid = (dp - dist_ij_km / c).abs()
        eye = torch.eye(n, device=alpha.device, dtype=torch.bool)
        mask = ~eye
        if edge_mask is not None:
            mask = mask & edge_mask.bool()
        if int(mask.sum().item()) < 3:
            return alpha.new_zeros(())
        dev = (alpha - 1.0).abs()[mask]
        r = resid[mask]
        if float(r.std()) < 1e-8:
            return alpha.new_zeros(())
        if mode == "mse":
            # Match |α-1| to mean-normalized residual scale (learnable scale via softplus)
            r_n = r / (r.mean().clamp_min(1e-6))
            # free positive scale absorbed: fit relative pattern via normalized MSE
            d_n = dev / (dev.mean().clamp_min(1e-6))
            return F.mse_loss(d_n, r_n)
        # corr mode: minimize 1 - pearson
        if float(dev.std()) < 1e-8:
            return alpha.new_zeros(())
        dev_c = (dev - dev.mean()) / (dev.std() + 1e-6)
        r_c = (r - r.mean()) / (r.std() + 1e-6)
        corr = (dev_c * r_c).mean()
        return 1.0 - corr

    def invert_event(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        tt_edge_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | float]:
        """
        Args (unbatched or B=1):
            x: (N,T) or (1,N,T)
            dist_ij_km: (N,N)
            dt_sec: scalar
            p_rel_sec: (N,)
            tt_edge_mask: optional (N,N) bool — edges used for TT supervision
        """
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0) if dist_ij_km.ndim == 2 else dist_ij_km
        if dt_sec.ndim == 0:
            dt = dt_sec.view(1)
        else:
            dt = dt_sec
        n = x.size(1)
        if station_mask is None:
            mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        else:
            mask = station_mask.unsqueeze(0) if station_mask.ndim == 1 else station_mask

        opt = torch.optim.Adam(list(self.parameters()), lr=self.cfg.lr)
        history = []
        dij = dist_ij_km if dist_ij_km.ndim == 2 else dist[0]
        for step in range(self.cfg.steps):
            opt.zero_grad(set_to_none=True)
            a2d = self.alpha_matrix()
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = self.rollout(
                x,
                alpha,
                dist,
                dt,
                mask,
                p_rel_sec=p_rel_sec.unsqueeze(0) if p_rel_sec.ndim == 1 else p_rel_sec,
                lag_mode=self.cfg.lag_mode,
            )
            pred_l = masked_mse(out["pred_next"], out["target_next"], mask)
            prior_l = (a2d - 1.0).pow(2).mean()
            tt_l = self.tt_align_loss(a2d, dij, p_rel_sec, edge_mask=tt_edge_mask)
            loss = pred_l + self.cfg.alpha_prior * prior_l + self.cfg.tt_align * tt_l
            loss.backward()
            opt.step()
            if step % max(1, self.cfg.steps // 10) == 0 or step == self.cfg.steps - 1:
                history.append(
                    {
                        "step": step,
                        "loss": float(loss.detach().cpu()),
                        "pred_mse": float(pred_l.detach().cpu()),
                        "alpha_dev": float((a2d - 1.0).abs().mean().detach().cpu()),
                        "tt_term": float(tt_l.detach().cpu()),
                    }
                )
        with torch.no_grad():
            a_final = self.alpha_matrix()
            alpha = a_final.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = self.rollout(
                x,
                alpha,
                dist,
                dt,
                mask,
                p_rel_sec=p_rel_sec.unsqueeze(0) if p_rel_sec.ndim == 1 else p_rel_sec,
                lag_mode=self.cfg.lag_mode,
            )
        return {
            "alpha": a_final.detach(),
            "pred_next": out["pred_next"].detach(),
            "target_next": out["target_next"].detach(),
            "history": history,
            "pred_mse": float(masked_mse(out["pred_next"], out["target_next"], mask).cpu()),
            "alpha_dev": float((a_final - 1.0).abs().mean().cpu()),
        }


def shuffle_waveforms_null(
    x: torch.Tensor,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Null: permute station waveforms only; keep geometry and picks fixed.

    Breaks the correspondence between observed envelopes and station positions.
    (A joint permutation of x+geometry+picks is NOT a null — it is a relabeling.)
    """
    n = x.size(0)
    perm = torch.randperm(n, generator=gen, device=x.device)
    return x[perm]


def scramble_geometry_null(
    dist_ij_km: torch.Tensor,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Null: permute electrode positions; keep waveforms fixed.

    dist'[i,j] = dist[perm[i], perm[j]]. Channel i keeps its signal but is
    assigned another electrode's coordinates → wrong Huygens lag/amplitude map.
    """
    n = dist_ij_km.size(0)
    perm = torch.randperm(n, generator=gen, device=dist_ij_km.device)
    return dist_ij_km[perm][:, perm].contiguous()


class DistanceAlphaInverter(nn.Module):
    """α_ij = softplus(b0 + b1·r̂_ij + b2·r̂_ij²), r̂ = dist / mean(off-diag).

    Few geometric degrees of freedom — paper ablation vs free edge α.
    """

    def __init__(self, cfg: EventInvertConfig | None = None):
        super().__init__()
        self.cfg = cfg or EventInvertConfig()
        self.b0 = nn.Parameter(torch.tensor(0.5413))
        self.b1 = nn.Parameter(torch.tensor(0.0))
        self.b2 = nn.Parameter(torch.tensor(0.0))
        self.prior = HuygensPriorKernel(
            gamma=self.cfg.gamma, wave_speed_km_s=self.cfg.wave_speed_km_s
        )
        self.response = LocalResponse("affine")
        with torch.no_grad():
            self.response.w_self.fill_(float(self.cfg.init_w_self))
            self.response.w_nb.fill_(float(self.cfg.init_w_nb))
        if self.cfg.freeze_self:
            with torch.no_grad():
                self.response.w_self.fill_(0.0)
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

    def _pred_loss(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor,
        dist: torch.Tensor,
        dt: torch.Tensor,
        mask: torch.Tensor,
        p_rel_sec: torch.Tensor,
    ) -> torch.Tensor:
        lag_mode = self.cfg.lag_mode
        horizon = int(self.cfg.horizon)
        out = self.rollout(
            x,
            alpha,
            dist,
            dt,
            mask,
            p_rel_sec=p_rel_sec,
            lag_mode=lag_mode,
            context_len=max(1, int(x.size(-1) * float(self.cfg.context_frac))) if horizon > 0 else None,
            horizon=horizon if horizon > 0 else None,
        )
        loss = masked_mse(out["pred_next"], out["target_next"], mask)
        if horizon > 0 and "rollout" in out and out["rollout"].numel() > 0:
            ctx = max(1, int(x.size(-1) * float(self.cfg.context_frac)))
            h = out["rollout"].size(-1)
            target = x[:, :, ctx : ctx + h]
            roll_l = masked_mse(out["rollout"], target, mask)
            w = float(self.cfg.next_step_weight)
            loss = w * loss + (1.0 - w) * roll_l
        return loss

    def invert_event(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | float]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0) if dist_ij_km.ndim == 2 else dist_ij_km
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        n = x.size(1)
        if station_mask is None:
            mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        else:
            mask = station_mask.unsqueeze(0) if station_mask.ndim == 1 else station_mask
        dij = dist_ij_km if dist_ij_km.ndim == 2 else dist[0]
        p_b = p_rel_sec.unsqueeze(0) if p_rel_sec.ndim == 1 else p_rel_sec
        params = [self.b0, self.b1, self.b2]
        if not self.cfg.freeze_response:
            params = params + [p for p in self.response.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.cfg.lr)
        for _ in range(self.cfg.steps):
            opt.zero_grad(set_to_none=True)
            a2d = self.alpha_matrix(dij)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            pred_l = self._pred_loss(x, alpha, dist, dt, mask, p_b)
            prior_l = (a2d - 1.0).pow(2).mean()
            loss = pred_l + self.cfg.alpha_prior * prior_l
            loss.backward()
            opt.step()
        with torch.no_grad():
            a_final = self.alpha_matrix(dij)
            alpha = a_final.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            pred_mse = float(self._pred_loss(x, alpha, dist, dt, mask, p_b).cpu())
        return {
            "alpha": a_final.detach(),
            "pred_mse": pred_mse,
            "alpha_dev": float((a_final - 1.0).abs().mean().cpu()),
            "b0": float(self.b0.detach().cpu()),
            "b1": float(self.b1.detach().cpu()),
            "b2": float(self.b2.detach().cpu()),
        }


def fit_shared_response_alpha_one(
    samples: list[dict],
    cfg: EventInvertConfig,
    device: torch.device,
    steps: int = 300,
) -> dict:
    """Fit one LocalResponse under α≡1 on a pool of epochs (Huygens KH only)."""
    prior = HuygensPriorKernel(gamma=cfg.gamma, wave_speed_km_s=cfg.wave_speed_km_s)
    response = LocalResponse("affine").to(device)
    with torch.no_grad():
        response.w_self.fill_(0.0 if cfg.freeze_self else cfg.init_w_self)
        response.w_nb.fill_(float(cfg.init_w_nb))
    if cfg.freeze_self:
        response.w_self.requires_grad_(False)
    rollout = RolloutPredictor(prior, response)
    opt = torch.optim.Adam([p for p in response.parameters() if p.requires_grad], lr=cfg.lr)
    horizon = int(cfg.horizon)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        total = samples[0]["x"].new_zeros(())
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
            a2d = (torch.ones(n, n, device=device) * (1.0 - eye))
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = rollout(
                x,
                alpha,
                dist,
                dt,
                mask,
                p_rel_sec=p,
                lag_mode=cfg.lag_mode,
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
            total = total + loss
        (total / max(len(samples), 1)).backward()
        opt.step()
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in response.state_dict().items()},
        "w_nb": float(response.w_nb.detach().cpu()),
        "w_self": float(response.w_self.detach().cpu()),
    }


def shuffle_picks_null(
    p_rel_sec: torch.Tensor,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Null: permute P-arrival times across stations; keep waveforms+geometry."""
    n = p_rel_sec.size(0)
    perm = torch.randperm(n, generator=gen, device=p_rel_sec.device)
    return p_rel_sec[perm]


def shuffle_stations_null(
    x: torch.Tensor,
    dist_ij_km: torch.Tensor,
    dist_src_km: torch.Tensor,
    p_rel_sec: torch.Tensor,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deprecated joint permutation (identity up to relabeling). Kept for API compat."""
    n = x.size(0)
    perm = torch.randperm(n, generator=gen, device=x.device)
    return x[perm], dist_ij_km[perm][:, perm], dist_src_km[perm], p_rel_sec[perm]
