# -*- coding: utf-8 -*-
"""Fit mixture weights on train windows; reinject frozen on held-out (no refit)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from hnf.huygens_deviation.losses import masked_mse
from hnf.propagation_dynamics.compositional.mixture import MixtureOperator


def fit_mixture(
    model: MixtureOperator,
    samples: list[dict],
    device: torch.device,
    *,
    steps: int = 200,
    lr: float = 5e-2,
    weight_l2: float = 0.0,
) -> dict:
    """Optimize gate (+ optionally response if unfrozen). Primitive priors are fixed."""
    model = model.to(device)
    params = [p for p in model.gate.parameters() if p.requires_grad]
    # allow tiny response adapt only if requires_grad
    params += [p for p in model.response.parameters() if p.requires_grad]
    if not params:
        # FixedGate single-regime: nothing to fit; report frozen weights
        with torch.no_grad():
            w = model.mechanism_weights().detach().cpu()
        return {
            "weights": {n: float(w[i]) for i, n in enumerate(model.names)},
            "weight_vec": w.tolist(),
            "history": [],
            "skipped_fit": True,
        }
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for t in range(steps):
        opt.zero_grad(set_to_none=True)
        total = None
        for sample in samples:
            x = sample["x"].to(device)
            dist = sample["dist_ij_km"].to(device)
            dt = sample["dt_sec"].to(device)
            out = model.predict_next(x, dist, dt)
            n = out["pred_next"].size(1)
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            loss = masked_mse(out["pred_next"], out["target_next"], mask)
            if weight_l2 > 0:
                # mild L2 on gate parameters (not toward uniform α — avoids anti-sparsity)
                reg = sum(p.pow(2).mean() for p in model.gate.parameters())
                loss = loss + float(weight_l2) * reg
            total = loss if total is None else total + loss
        assert total is not None
        (total / max(len(samples), 1)).backward()
        opt.step()
        if (t + 1) % max(1, steps // 5) == 0 or t == 0:
            with torch.no_grad():
                hist.append(
                    {
                        "step": t + 1,
                        "loss": float((total / max(len(samples), 1)).cpu()),
                        "weights": model.mechanism_weights().detach().cpu().tolist(),
                    }
                )
    with torch.no_grad():
        w = model.mechanism_weights().detach().cpu()
    return {
        "weights": {n: float(w[i]) for i, n in enumerate(model.names)},
        "weight_vec": w.tolist(),
        "history": hist,
    }


@torch.no_grad()
def eval_mse(
    model: MixtureOperator,
    samples: list[dict],
    device: torch.device,
    weights: torch.Tensor | None = None,
) -> float:
    model = model.to(device)
    errs = []
    for sample in samples:
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dt = sample["dt_sec"].to(device)
        out = model.predict_next(x, dist, dt, weights=weights)
        n = out["pred_next"].size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=device)
        errs.append(float(masked_mse(out["pred_next"], out["target_next"], mask).cpu()))
    return float(np.mean(errs)) if errs else float("nan")


def reinject_closure(
    fitted: MixtureOperator,
    heldout: list[dict],
    device: torch.device,
    *,
    ones_model: MixtureOperator | None = None,
) -> dict:
    """Freeze mechanisms; evaluate on held-out. Compare to α≡ uniform single if given."""
    fitted = fitted.to(device)
    fitted.freeze_mechanisms_()
    w = fitted.mechanism_weights().detach()
    mse_named = eval_mse(fitted, heldout, device, weights=w)
    # wrong: permute weights if K>1
    if len(fitted.names) > 1:
        perm = torch.randperm(len(fitted.names))
        w_wrong = w[perm]
        if float(w_wrong.sum()) > 1e-8:
            w_wrong = w_wrong / w_wrong.sum()
        mse_wrong = eval_mse(fitted, heldout, device, weights=w_wrong)
    else:
        mse_wrong = mse_named
    # uniform mixture baseline
    w_uni = torch.ones_like(w) / max(len(fitted.names), 1)
    mse_uniform = eval_mse(fitted, heldout, device, weights=w_uni)
    rel_vs_uniform = (mse_uniform - mse_named) / max(mse_named, 1e-6)
    rel_wrong = (mse_wrong - mse_named) / max(mse_named, 1e-6)
    closure_ok = bool(rel_vs_uniform >= -0.02 and rel_wrong > 0.02) if len(fitted.names) > 1 else True
    # single-mech: closure means frozen weights beat uniform only when multi
    return {
        "mse_named": mse_named,
        "mse_uniform": mse_uniform,
        "mse_wrong_perm": mse_wrong,
        "rel_vs_uniform": float(rel_vs_uniform),
        "rel_wrong_vs_named": float(rel_wrong),
        "heldout_closure_pass": bool(closure_ok),
        "frozen_weights": {n: float(w[i]) for i, n in enumerate(fitted.names)},
    }
