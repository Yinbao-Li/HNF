# -*- coding: utf-8 -*-
"""NOAA SST sensor network windows for Propagation-Dynamics regime ablation.

Contract matches EEG/STEAD invert API: ``x`` (N,T), pairwise distances, dt, p_rel.
Sensors = 128 fixed ocean sites from RecFNO splits; time = weekly SST.

Distances are Euclidean on the normalized [-1,1]^2 sensor embedding (same slot
as EEG ``dist_ij_km`` — prior hyperparameters are matched-budget, not physical km).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from hnf.sst_dataset import (
    FIELD_KEY,
    OUT_H,
    OUT_W,
    SST_H5,
    SST_MEAN,
    SST_SENSOR_POS,
    SST_STD,
    SST_TEST,
    SST_TRAIN,
    SST_VAL,
    build_sensor_coords,
)


def _load_sensor_series(
    indices: list[int] | slice | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (T, N) SST at sensors and land-safe positions."""
    pos = SST_SENSOR_POS
    with h5py.File(SST_H5, "r") as f:
        raw = np.asarray(f[FIELD_KEY][:], dtype=np.float32)  # (T, 360*180) or (T,H,W)
    if raw.ndim == 2:
        # RecFNO layout: flattened lon-major then lat after reshape in sst_dataset
        cube = raw.reshape(raw.shape[0], 1, 360, 180).transpose(0, 1, 3, 2)
        cube = np.flip(cube, axis=2)  # (T,1,180,360)
        fields = cube[:, 0]
    elif raw.ndim == 3:
        fields = raw
    else:
        raise ValueError(f"Unexpected SST shape {raw.shape}")
    fields = np.nan_to_num(fields, nan=0.0)
    if indices is not None:
        fields = fields[indices]
    series = np.stack([fields[:, int(r), int(c)] for r, c in pos], axis=1)  # (T,N)
    series = (series - float(SST_MEAN)) / float(SST_STD)
    return series.astype(np.float32), pos


def _pairwise_dist(coords: torch.Tensor) -> torch.Tensor:
    """(N,2) → (N,N) Euclidean distances."""
    d = coords.unsqueeze(0) - coords.unsqueeze(1)
    return torch.linalg.norm(d, dim=-1).clamp_min(0.0)


class SSTSensorWindowDataset(Dataset):
    """Sliding weekly windows on the 128-sensor SST graph."""

    def __init__(
        self,
        split: str = "val",
        seq_len: int = 52,
        stride: int = 4,
        max_windows: Optional[int] = 128,
        year_block: int = 52,
        seed: int = 42,
        smooth_win: int = 1,
    ):
        if not SST_H5.is_file():
            raise FileNotFoundError(f"SST data not found: {SST_H5}")
        split = str(split).lower()
        if split == "train":
            frame_idx = SST_TRAIN
        elif split == "val":
            frame_idx = SST_VAL
        elif split == "test":
            frame_idx = SST_TEST
        else:
            raise ValueError(split)

        series, _ = _load_sensor_series(frame_idx)  # (T,N)
        if smooth_win > 1:
            k = int(smooth_win)
            pad = k // 2
            ap = np.pad(series, ((pad, pad), (0, 0)), mode="edge")
            csum = np.cumsum(ap, axis=0)
            series = (csum[k:] - csum[:-k]) / float(k)

        self.series = series
        self.seq_len = int(seq_len)
        self.dt_sec = 1.0  # one week in abstract time units
        self.year_block = int(year_block)

        coords = build_sensor_coords(h=OUT_H, w=OUT_W)
        self.dist_ij = _pairwise_dist(coords)
        # reference = geographic centroid of sensors
        cref = coords.mean(dim=0, keepdim=True)
        self.dist_src = torch.linalg.norm(coords - cref, dim=-1)

        t_total = series.shape[0]
        starts = list(range(0, max(1, t_total - self.seq_len + 1), max(1, int(stride))))
        if max_windows is not None and len(starts) > int(max_windows):
            rng = np.random.default_rng(seed)
            starts = sorted(rng.choice(starts, size=int(max_windows), replace=False).tolist())
        self._starts = starts
        # absolute frame index for subject blocking (within full NOAA timeline)
        self._frame0 = int(frame_idx[0]) if frame_idx else 0

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, idx: int) -> dict:
        t0 = int(self._starts[idx])
        chunk = self.series[t0 : t0 + self.seq_len]  # (T,N)
        x = torch.from_numpy(chunk.T.copy())  # (N,T)
        n = x.size(0)
        abs_t = self._frame0 + t0
        # bootstrap unit ≈ year block on absolute timeline
        subject_id = f"yr{abs_t // max(self.year_block, 1)}"
        return {
            "x": x,
            "dist_ij_km": self.dist_ij.clone(),
            "dist_src_km": self.dist_src.clone(),
            "dt_sec": torch.tensor(self.dt_sec, dtype=torch.float32),
            "p_rel_sec": torch.zeros(n, dtype=torch.float32),
            "n_stations": int(n),
            "source_id": f"sst_t{abs_t}",
            "subject_id": subject_id,
            "clinical_group": "sst",
            "label": 0,
            "station_mask": torch.ones(n, dtype=torch.bool),
        }
