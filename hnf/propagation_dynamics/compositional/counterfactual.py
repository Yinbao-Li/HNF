# -*- coding: utf-8 -*-
"""Counterfactuals for compositional mechanisms."""

from __future__ import annotations

from typing import Sequence

import torch

from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.huygens_deviation.losses import masked_mse
from hnf.propagation_dynamics.compositional.mixture import MixtureOperator


def _mse(model: MixtureOperator, x, dist, dt, weights=None) -> float:
    out = model.predict_next(x, dist, dt, weights=weights)
    n = out["pred_next"].size(1)
    mask = torch.ones(1, n, dtype=torch.bool, device=out["pred_next"].device)
    return float(masked_mse(out["pred_next"], out["target_next"], mask).cpu())


@torch.no_grad()
def removal_effects(
    model: MixtureOperator,
    x: torch.Tensor,
    dist: torch.Tensor,
    dt: torch.Tensor,
) -> dict[str, float]:
    """Set α_k=0 (renormalize remaining for softmax-like fairness)."""
    base_w = model.mechanism_weights().detach().clone()
    base = _mse(model, x, dist, dt, weights=base_w)
    effects = {"baseline_mse": base}
    for i, name in enumerate(model.names):
        w = base_w.clone()
        w[i] = 0.0
        if float(w.sum()) > 1e-8:
            w = w / w.sum()
        mse = _mse(model, x, dist, dt, weights=w)
        effects[f"remove_{name}_mse"] = mse
        effects[f"remove_{name}_delta"] = mse - base
    return effects


@torch.no_grad()
def strength_perturbations(
    model: MixtureOperator,
    x: torch.Tensor,
    dist: torch.Tensor,
    dt: torch.Tensor,
    factors: Sequence[float] = (0.0, 0.5, 2.0),
) -> dict[str, float]:
    """α_k → c·α_k then renormalize; report Δmse vs baseline."""
    base_w = model.mechanism_weights().detach().clone()
    base = _mse(model, x, dist, dt, weights=base_w)
    out = {"baseline_mse": base}
    for i, name in enumerate(model.names):
        for c in factors:
            w = base_w.clone()
            w[i] = float(c) * w[i]
            if float(w.sum()) > 1e-8:
                w = w / w.sum()
            mse = _mse(model, x, dist, dt, weights=w)
            out[f"{name}_x{c}_delta"] = mse - base
    return out


@torch.no_grad()
def wrong_geometry_effect(
    model: MixtureOperator,
    x: torch.Tensor,
    dist: torch.Tensor,
    dt: torch.Tensor,
    seed: int = 0,
) -> dict[str, float]:
    base_w = model.mechanism_weights().detach().clone()
    base = _mse(model, x, dist, dt, weights=base_w)
    gen = torch.Generator(device=dist.device)
    gen.manual_seed(int(seed))
    dist_g = scramble_geometry_null(dist if dist.ndim == 2 else dist[0], gen=gen)
    mse_g = _mse(model, x, dist_g, dt, weights=base_w)
    return {"baseline_mse": base, "wrong_geom_mse": mse_g, "wrong_geom_delta": mse_g - base}
