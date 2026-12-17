# -*- coding: utf-8 -*-
"""Unified Physical Computational Primitive P(X; G, Θ, α).

Wave / instantaneous / (graph-)diffusion are special cases of one operator
family parameterized by continuous mechanism coordinates Θ.

Multi-primitive mixture (``compositional/``) is PAUSED.
"""

from hnf.propagation_dynamics.unified.alpha_coords import (
    MechanismDeviation,
    apply_alpha,
    wrap_legacy_alpha,
)
from hnf.propagation_dynamics.unified.continuum import (
    continuity_report,
    kernel_path_metrics,
    path_thetas,
    probe_mse_along_path,
)
from hnf.propagation_dynamics.unified.dynamics import (
    dynamics_along_path,
    impulse_response_stats,
    path_continuity_gate,
)
from hnf.propagation_dynamics.unified.kernel import UnifiedInteractionKernel
from hnf.propagation_dynamics.unified.mechanism_coords import (
    NAMED_REGIMES,
    MechanismTheta,
    interpolate_theta,
    named_theta,
)
from hnf.propagation_dynamics.unified.operator import UnifiedOperator
from hnf.propagation_dynamics.unified.special_cases import (
    ExactPriorAdapter,
    kernel_pair,
    special_case_operator,
)
from hnf.propagation_dynamics.unified.theta_paths import (
    build_theta_path,
    phase_label,
    telegraph_relaxation,
    theta_wave_to_diffusion,
)

__all__ = [
    "MechanismTheta",
    "NAMED_REGIMES",
    "named_theta",
    "interpolate_theta",
    "UnifiedInteractionKernel",
    "UnifiedOperator",
    "ExactPriorAdapter",
    "special_case_operator",
    "kernel_pair",
    "MechanismDeviation",
    "wrap_legacy_alpha",
    "apply_alpha",
    "build_theta_path",
    "theta_wave_to_diffusion",
    "telegraph_relaxation",
    "phase_label",
    "dynamics_along_path",
    "impulse_response_stats",
    "path_continuity_gate",
    "path_thetas",
    "kernel_path_metrics",
    "probe_mse_along_path",
    "continuity_report",
]
