# -*- coding: utf-8 -*-
"""Huygens-based Propagation Deviation Operator (STEAD Phase-1).

Scientific claim: spatiotemporal evolution ≈ local secondary-source recursion
under a Huygens prior K_H, with reality K_real = K_H ⊙ α. The invertible object
is the deviation field α, not a black-box waveform mapper.
"""

from hnf.huygens_deviation.model import (
    AblationMode,
    HuygensDeviationOperator,
    build_operator,
)
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset

__all__ = [
    "AblationMode",
    "HuygensDeviationOperator",
    "STEADMultiStationEventDataset",
    "build_operator",
]
