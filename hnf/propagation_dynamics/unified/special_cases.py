# -*- coding: utf-8 -*-
"""Named regimes as special cases of the unified operator.

Two backends:
  - ``exact``: delegates to legacy ``build_prior`` (bit-stable vs Tier-1/2/2.5)
  - ``unified``: continuous Θ family at the named corner

Tier pipelines keep using ``hnf.propagation_dynamics.priors`` unchanged.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from hnf.propagation_dynamics.priors import build_prior
from hnf.propagation_dynamics.unified.mechanism_coords import (
    MechanismTheta,
    named_theta,
)
from hnf.propagation_dynamics.unified.operator import UnifiedOperator

Backend = Literal["exact", "unified"]

_ALIAS = {
    "huygens": "wave",
    "instant": "instantaneous",
    "lag0": "instantaneous",
    "graph": "graph_diffusion",
    "graph-diffusion": "graph_diffusion",
}

_NAMED_OK = {
    "wave",
    "instantaneous",
    "diffusion",
    "graph_diffusion",
    "graph_diffusion_sst_closure",
}


def _canonical_kind(kind: str, length_scale: float | None = None) -> str:
    k = _ALIAS.get(str(kind).lower().strip(), str(kind).lower().strip())
    if k == "graph_diffusion" and length_scale is not None and float(length_scale) >= 0.4:
        return "graph_diffusion_sst_closure"
    return k


def _theta_for_kind(kind: str, prior_kw: dict[str, Any]) -> MechanismTheta:
    ls = prior_kw.get("length_scale")
    name = _canonical_kind(kind, float(ls) if ls is not None else None)
    if name not in _NAMED_OK and name != "graph_diffusion_rdg":
        # fall back: map rdg → sst closure coords for bookkeeping only
        if "rdg" in name:
            name = "graph_diffusion_sst_closure"
        else:
            name = "wave"
    overrides = {
        kk: vv
        for kk, vv in prior_kw.items()
        if kk in MechanismTheta.__dataclass_fields__
    }
    return named_theta(name if name in _NAMED_OK else "wave", **overrides)


class ExactPriorAdapter(nn.Module):
    """Legacy prior as a drop-in (amp, lag) module under the unified contract."""

    def __init__(self, kind: str, **prior_kwargs: Any):
        super().__init__()
        self.kind = str(kind)
        self.prior = build_prior(kind, **prior_kwargs)  # type: ignore[arg-type]
        self.theta = _theta_for_kind(kind, prior_kwargs)

    def forward(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
        p_rel_sec: torch.Tensor | None = None,
        lag_mode: str = "geometry",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.prior(
            dist_ij,
            dt_sec,
            station_mask,
            p_rel_sec=p_rel_sec,
            lag_mode=lag_mode,
        )


def special_case_operator(
    kind: str,
    *,
    backend: Backend = "exact",
    **kwargs: Any,
) -> UnifiedOperator | ExactPriorAdapter:
    """STEAD wave / EEG instantaneous / SST graph-diffusion as special cases."""
    prior_kw: dict[str, Any] = {}
    for key in (
        "gamma",
        "wave_speed",
        "length_scale",
        "diffusivity",
        "diff_time",
        "eps",
        "rdg_b0",
        "rdg_b1",
        "rdg_b2",
    ):
        if key in kwargs:
            prior_kw[key] = kwargs[key]

    k = _ALIAS.get(str(kind).lower().strip(), str(kind).lower().strip())

    if backend == "exact":
        return ExactPriorAdapter(k, **prior_kw)

    canon = _canonical_kind(k, prior_kw.get("length_scale"))
    if canon not in _NAMED_OK:
        raise ValueError(f"No unified special case for {kind!r}")
    overrides = {
        kk: vv
        for kk, vv in prior_kw.items()
        if kk in MechanismTheta.__dataclass_fields__
    }
    return UnifiedOperator.from_named(canon, **overrides)


def kernel_pair(
    kind: str,
    dist_ij: torch.Tensor,
    dt_sec: torch.Tensor,
    *,
    backend: Backend = "exact",
    station_mask: torch.Tensor | None = None,
    p_rel_sec: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    obj = special_case_operator(kind, backend=backend, **kwargs)
    if isinstance(obj, UnifiedOperator):
        return obj.interaction(dist_ij, dt_sec, station_mask, p_rel_sec)
    return obj(dist_ij, dt_sec, station_mask, p_rel_sec)
