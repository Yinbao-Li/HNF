# -*- coding: utf-8 -*-
"""Compositional multi-primitive mixture — PAUSED.

Active framework: ``hnf.propagation_dynamics.unified``
(Unified Physical Computational Primitive). See
``docs/propagation_dynamics/UNIFIED_PHYSICAL_COMPUTATIONAL_PRIMITIVE.md``.

This package is kept for archival / possible future return only.
"""

from hnf.propagation_dynamics.compositional.counterfactual import (
    removal_effects,
    strength_perturbations,
    wrong_geometry_effect,
)
from hnf.propagation_dynamics.compositional.gating import (
    FixedGate,
    LinearMixtureGate,
    SoftmaxGate,
    build_gate,
)
from hnf.propagation_dynamics.compositional.mixture import MixtureOperator
from hnf.propagation_dynamics.compositional.primitives import (
    PRIMITIVE_NAMES,
    MechanismPrimitive,
    PrimitiveSpec,
    build_primitive_bank,
    default_specs,
)
from hnf.propagation_dynamics.compositional.redundancy import (
    drive_gram,
    mark_identifiability,
)
from hnf.propagation_dynamics.compositional.reinject import (
    eval_mse,
    fit_mixture,
    reinject_closure,
)

__all__ = [
    "PRIMITIVE_NAMES",
    "PrimitiveSpec",
    "MechanismPrimitive",
    "default_specs",
    "build_primitive_bank",
    "SoftmaxGate",
    "LinearMixtureGate",
    "FixedGate",
    "build_gate",
    "MixtureOperator",
    "fit_mixture",
    "eval_mse",
    "reinject_closure",
    "removal_effects",
    "strength_perturbations",
    "wrong_geometry_effect",
    "drive_gram",
    "mark_identifiability",
]

PAUSED = True
PAUSE_REASON = "Superseded by unified P(X;G,Θ) framework; mixture not active."
