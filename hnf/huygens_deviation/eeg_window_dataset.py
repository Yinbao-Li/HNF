# -*- coding: utf-8 -*-
"""EEG multi-electrode windows for Huygens deviation Phase-2.

Adapts ``EEGDataset`` (ds004504 / synthetic) into the same sample contract as
STEAD events: ``x`` (C,T) envelopes, pairwise distances, dt, dummy picks.

Distances are scalp chord lengths on a unit sphere × ``scalp_radius`` (default
0.1 → treat as “metres” in the shared prior’s distance slot). Effective
``wave_speed`` is a prior hyperparameter, not literal neural conduction speed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from hnf.eeg_dataset import STANDARD_10_20, EEGDataset
from hnf.eeg_geometry import electrode_xyz, pairwise_chord_distance

try:
    from hnf.eeg_bandpass import bandpass_filter
except ImportError:  # pragma: no cover
    bandpass_filter = None  # type: ignore[misc, assignment]


def _envelope(x: np.ndarray, win: int = 5) -> np.ndarray:
    """Non-negative channel envelope via |x| + short box smooth. (C,T)"""
    a = np.abs(x.astype(np.float32))
    if win <= 1:
        return a
    k = int(win)
    pad = k // 2
    ap = np.pad(a, ((0, 0), (pad, pad)), mode="edge")
    csum = np.cumsum(ap, axis=1)
    out = (csum[:, k:] - csum[:, :-k]) / float(k)
    return out.astype(np.float32)


class EEGHuygensWindowDataset(Dataset):
    """One sample = one EEG epoch as a C-node graph for α inversion / rollout."""

    def __init__(
        self,
        data_dir: str | Path = "external_data/eeg_adftd",
        split: str = "val",
        max_epochs: Optional[int] = 128,
        sample_rate: int = 128,
        epoch_sec: float = 2.0,
        stride_sec: float = 2.0,
        seq_len: Optional[int] = 80,
        scalp_radius: float = 0.1,
        envelope_win: int = 5,
        band: Optional[str] = None,
        seed: int = 42,
        synthetic_if_missing: bool = True,
        channel_names: tuple[str, ...] = STANDARD_10_20,
    ):
        self.channel_names = channel_names
        self.scalp_radius = float(scalp_radius)
        self.envelope_win = int(envelope_win)
        self.band = band
        self.seq_len = seq_len
        self.sample_rate = int(sample_rate)
        self.dt_sec = 1.0 / float(self.sample_rate)

        xyz = electrode_xyz(channel_names)
        chord = pairwise_chord_distance(xyz)
        self.dist_ij = torch.from_numpy(chord * self.scalp_radius)  # (C,C)
        # “source” proxy = Cz if present else centroid → distance for forward_bias
        names = list(channel_names)
        if "Cz" in names:
            src = xyz[names.index("Cz")]
        else:
            src = xyz.mean(axis=0)
            src = src / (np.linalg.norm(src) + 1e-12)
        self.dist_src = torch.from_numpy(
            (np.linalg.norm(xyz - src[None, :], axis=1) * self.scalp_radius).astype(np.float32)
        )

        self.base = EEGDataset(
            data_dir=data_dir,
            split=split,
            sample_rate=sample_rate,
            epoch_sec=epoch_sec,
            stride_sec=stride_sec,
            n_channels=len(channel_names),
            synthetic_if_missing=synthetic_if_missing,
            cache_resampled=True,
            seed=seed,
        )
        n = len(self.base)
        if max_epochs is not None and n > int(max_epochs):
            rng = np.random.default_rng(seed)
            self._indices = sorted(rng.choice(n, size=int(max_epochs), replace=False).tolist())
        else:
            self._indices = list(range(n))

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict:
        raw = self.base[self._indices[idx]]
        x_np = raw["x"].numpy()  # (C, T_full)
        if self.band is not None:
            if bandpass_filter is None:
                raise RuntimeError("bandpass_filter unavailable")
            x_np = bandpass_filter(x_np, self.sample_rate, self.band)
        env = _envelope(x_np, self.envelope_win)
        if self.seq_len is not None and env.shape[1] > int(self.seq_len):
            # take middle crop for comparable length to STEAD probes
            t0 = (env.shape[1] - int(self.seq_len)) // 2
            env = env[:, t0 : t0 + int(self.seq_len)]
        elif self.seq_len is not None and env.shape[1] < int(self.seq_len):
            pad = np.zeros((env.shape[0], int(self.seq_len)), dtype=np.float32)
            pad[:, : env.shape[1]] = env
            env = pad

        c = env.shape[0]
        # No pick times: lag_mode should stay geometry; fill zeros for API parity
        p_rel = torch.zeros(c, dtype=torch.float32)

        sid = str(raw["subject_id"])
        start = int(raw["start"])
        return {
            "x": torch.from_numpy(env),
            "dist_ij_km": self.dist_ij.clone(),  # name kept for shared invert API
            "dist_src_km": self.dist_src.clone(),
            "dt_sec": torch.tensor(self.dt_sec, dtype=torch.float32),
            "p_rel_sec": p_rel,
            "n_stations": int(c),
            "source_id": f"{sid}_t{start}",
            "subject_id": sid,
            "clinical_group": str(raw.get("clinical_group", "")),
            "band": self.band or "broadband",
            "label": int(raw["label"]),
            "station_mask": torch.ones(c, dtype=torch.bool),
        }
