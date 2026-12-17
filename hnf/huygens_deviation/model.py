# -*- coding: utf-8 -*-
"""End-to-end Huygens Propagation Deviation Operator."""

from __future__ import annotations

from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from hnf.huygens_deviation.baselines import (
    ConvSpatioTemporalBaseline,
    IdentityPersistBaseline,
    LinearGraphBaseline,
)
from hnf.huygens_deviation.deviation_field import DeviationField
from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.prior_kernel import HuygensPriorKernel
from hnf.huygens_deviation.rollout import RolloutPredictor


class AblationMode(str, Enum):
    FIXED_KH = "fixed_kh"  # K_H only, α≡1
    LEARNABLE_KERNEL = "learnable_kernel"  # free adjacency baseline
    HUYGENS_ALPHA = "huygens_alpha"  # K_H ⊙ α
    BLACKBOX_CONV = "blackbox_conv"
    PERSIST = "persist"


class HuygensDeviationOperator(nn.Module):
    """Interpretable rollout with explicit α under Huygens prior."""

    def __init__(
        self,
        mode: AblationMode | str = AblationMode.HUYGENS_ALPHA,
        gamma: float = 1e-4,
        wave_speed_km_s: float = 6.0,
        learnable_prior: bool = False,
        alpha_mode: str = "residual",
        response_mode: str = "affine",
        hidden: int = 64,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.mode = AblationMode(mode)
        self.prior = HuygensPriorKernel(
            gamma=gamma,
            wave_speed_km_s=wave_speed_km_s,
            learnable_gamma=learnable_prior and self.mode == AblationMode.HUYGENS_ALPHA,
            learnable_wave_speed=learnable_prior and self.mode == AblationMode.HUYGENS_ALPHA,
        )
        if self.mode == AblationMode.FIXED_KH:
            self.alpha_net = DeviationField(mode="ones")
        elif self.mode == AblationMode.HUYGENS_ALPHA:
            self.alpha_net = DeviationField(
                mode=alpha_mode, hidden=hidden, residual_scale=residual_scale
            )
        else:
            self.alpha_net = None

        self.response = LocalResponse(response_mode)
        self.rollout = RolloutPredictor(self.prior, self.response)

        self.persist = IdentityPersistBaseline()
        self.free_kernel = LinearGraphBaseline()
        self.blackbox = ConvSpatioTemporalBaseline(hidden=hidden)

    def forward(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dist_src_km: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor,
        xy_km: torch.Tensor | None = None,
        context_len: int | None = None,
        horizon: int | None = None,
    ) -> dict[str, Any]:
        if self.mode == AblationMode.PERSIST:
            pred = self.persist(x, station_mask)
            return {
                "pred_next": pred,
                "target_next": x[:, :, 1:],
                "alpha": torch.ones(
                    x.size(0), x.size(1), x.size(1), x.size(2), device=x.device
                ),
            }
        if self.mode == AblationMode.LEARNABLE_KERNEL:
            pred = self.free_kernel(x, station_mask)
            return {
                "pred_next": pred,
                "target_next": x[:, :, 1:],
                "alpha": torch.ones(
                    x.size(0), x.size(1), x.size(1), x.size(2), device=x.device
                ),
            }
        if self.mode == AblationMode.BLACKBOX_CONV:
            pred = self.blackbox(x, station_mask)
            return {
                "pred_next": pred,
                "target_next": x[:, :, 1:],
                "alpha": torch.ones(
                    x.size(0), x.size(1), x.size(1), x.size(2), device=x.device
                ),
            }

        assert self.alpha_net is not None
        alpha = self.alpha_net(x, dist_ij_km, dist_src_km, station_mask, xy_km)
        return self.rollout(
            x,
            alpha,
            dist_ij_km,
            dt_sec,
            station_mask,
            context_len=context_len,
            horizon=horizon,
        )

    @torch.no_grad()
    def counterfactual(
        self,
        batch: dict[str, torch.Tensor],
        edge_scale: torch.Tensor | float,
        context_len: int,
        horizon: int,
        block_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Edit α (global scale or edge mask) and re-rollout."""
        if self.mode not in {AblationMode.FIXED_KH, AblationMode.HUYGENS_ALPHA}:
            raise RuntimeError("Counterfactual requires Huygens modes")
        x = batch["x"]
        alpha = self.alpha_net(
            x,
            batch["dist_ij_km"],
            batch["dist_src_km"],
            batch["station_mask"],
            batch.get("xy_km"),
        )
        alpha_edit = alpha * float(edge_scale) if isinstance(edge_scale, (int, float)) else alpha * edge_scale
        if block_mask is not None:
            # block_mask: (B,N,N) True = zero that edge
            alpha_edit = alpha_edit * (~block_mask).unsqueeze(-1).to(dtype=alpha.dtype)
        return self.rollout.counterfactual_rollout(
            x,
            alpha,
            batch["dist_ij_km"],
            batch["dt_sec"],
            batch["station_mask"],
            alpha_edit,
            context_len,
            horizon,
        )


def build_operator(mode: str, **kwargs) -> HuygensDeviationOperator:
    return HuygensDeviationOperator(mode=mode, **kwargs)
