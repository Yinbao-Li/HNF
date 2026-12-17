# -*- coding: utf-8 -*-
"""Lightweight FFT bandpass for EEG Huygens band probes (no SciPy)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from hnf.eeg_clinical import FEATURE_BANDS_HZ

BAND_LIMITS_HZ: Dict[str, Tuple[float, float]] = {
    name: (float(lo), float(hi)) for name, lo, hi in FEATURE_BANDS_HZ
}


def bandpass_filter(
    x: np.ndarray,
    sample_rate: float,
    band: str,
) -> np.ndarray:
    """Zero-phase FFT bandpass. ``x`` shape ``(C, T)`` → same shape float32."""
    if band not in BAND_LIMITS_HZ:
        raise KeyError(f"Unknown band {band!r}; choose from {sorted(BAND_LIMITS_HZ)}")
    lo, hi = BAND_LIMITS_HZ[band]
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected (C,T), got {x.shape}")
    c, t = x.shape
    spec = np.fft.rfft(x, axis=1)
    freqs = np.fft.rfftfreq(t, d=1.0 / float(sample_rate))
    mask = (freqs >= lo) & (freqs < hi)
    spec[:, ~mask] = 0.0
    y = np.fft.irfft(spec, n=t, axis=1)
    return y.astype(np.float32)
