# -*- coding: utf-8 -*-
"""Per-channel Huygens front-end for EEG (temporal light cone within one trace).

See ``docs/eeg/EEG_PER_CHANNEL_HUYGENS_PROTOCOL.md``.
"""

from hnf.huygens_per_channel.frontend import (
    THETA_FEATURES,
    PerChannelHuygensFrontEnd,
    extract_theta,
    masked_reconstruction_loss,
)

__all__ = [
    "PerChannelHuygensFrontEnd",
    "THETA_FEATURES",
    "extract_theta",
    "masked_reconstruction_loss",
]
