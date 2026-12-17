# -*- coding: utf-8 -*-
"""Redundancy / non-identifiability diagnostics for primitives."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from hnf.propagation_dynamics.compositional.mixture import MixtureOperator


@torch.no_grad()
def drive_gram(
    model: MixtureOperator,
    x: torch.Tensor,
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
) -> dict:
    """Correlation / Gram of per-mechanism drives (flattened over N,T)."""
    drives = model.per_mech_drive(x, dist_ij, dt_sec)
    names = list(model.names)
    mats = []
    for n in names:
        v = drives[n].reshape(-1).float().cpu().numpy()
        v = v - v.mean()
        mats.append(v)
    M = np.stack(mats, axis=0)  # (K, D)
    # correlation matrix
    norms = np.linalg.norm(M, axis=1, keepdims=True).clip(min=1e-8)
    Mn = M / norms
    corr = Mn @ Mn.T
    gram = M @ M.T
    # flag pairs with |corr| > thresh as non-identifiable candidates
    thresh = 0.95
    redundant_pairs = []
    k = len(names)
    for i in range(k):
        for j in range(i + 1, k):
            if abs(float(corr[i, j])) >= thresh:
                redundant_pairs.append(
                    {"a": names[i], "b": names[j], "corr": float(corr[i, j])}
                )
    return {
        "names": names,
        "corr": corr.tolist(),
        "gram": gram.tolist(),
        "redundant_pairs": redundant_pairs,
        "max_offdiag_abs_corr": float(
            np.max(np.abs(corr - np.eye(k))) if k > 1 else 0.0
        ),
    }


def mark_identifiability(gram_report: dict, weight_cv: dict | None = None) -> dict:
    """Combine redundancy + weight instability into a claim gate."""
    red = gram_report.get("redundant_pairs") or []
    unstable = []
    if weight_cv:
        for name, cv in weight_cv.items():
            if cv is not None and float(cv) > 0.5:
                unstable.append(name)
    identifiable = len(red) == 0 and len(unstable) == 0
    return {
        "identifiable": bool(identifiable),
        "redundant_pairs": red,
        "unstable_weights": unstable,
        "note": (
            "OK to name mechanisms"
            if identifiable
            else "Mark non-identifiable — do not claim distinct mechanisms"
        ),
    }
