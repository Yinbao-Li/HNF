# -*- coding: utf-8 -*-
"""Compositional local-propagation primitives (interpretable K_k dictionary).

Each primitive wraps an existing PropagationPrior with a stable name and
matched-budget hyperparameters. Primitives are independently ablatable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from hnf.propagation_dynamics.priors import PriorKind, build_prior

# Closed dictionary for Phase-1 SST compositional study
PRIMITIVE_NAMES: tuple[str, ...] = (
    "graph_diffusion",
    "instantaneous",
    "diffusion",
    "wave",
)


@dataclass
class PrimitiveSpec:
    name: str
    gamma: float = 2.0
    wave_speed: float = 2.0
    diffusivity: float = 0.05
    diff_time: float = 1.0
    length_scale: float = 0.5  # SST H1c′-aligned support for graph_diffusion


def default_specs(names: Sequence[str] | None = None) -> list[PrimitiveSpec]:
    names = list(names) if names is not None else list(PRIMITIVE_NAMES)
    out = []
    for n in names:
        # matched budget; graph_diffusion keeps wider ℓ from SST closure track
        ls = 0.5 if n == "graph_diffusion" else 0.05
        out.append(PrimitiveSpec(name=str(n), length_scale=ls))
    return out


class MechanismPrimitive(nn.Module):
    """One named K_k: amp, lag = prior(dist, dt)."""

    def __init__(self, spec: PrimitiveSpec):
        super().__init__()
        self.spec = spec
        self.name = str(spec.name)
        self.prior = build_prior(
            self.name,  # type: ignore[arg-type]
            gamma=spec.gamma,
            wave_speed=spec.wave_speed,
            diffusivity=spec.diffusivity,
            diff_time=spec.diff_time,
            length_scale=spec.length_scale,
        )

    def forward(
        self,
        dist_ij: torch.Tensor,
        dt_sec: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lag_mode = "geometry" if self.name in {"wave", "huygens"} else "geometry"
        return self.prior(
            dist_ij,
            dt_sec,
            station_mask,
            p_rel_sec=None,
            lag_mode=lag_mode,
        )


def build_primitive_bank(names: Sequence[str] | None = None) -> nn.ModuleDict:
    specs = default_specs(names)
    return nn.ModuleDict({s.name: MechanismPrimitive(s) for s in specs})
