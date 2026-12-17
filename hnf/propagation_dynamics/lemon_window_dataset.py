# -*- coding: utf-8 -*-
"""LEMON multi-electrode windows for independent Propagation-Dynamics replication."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from hnf.eeg_ds005385 import AHEPA_19
from hnf.eeg_geometry import electrode_xyz, pairwise_chord_distance
from hnf.eeg_lemon import list_lemon_subjects, load_lemon_ahepa19
from hnf.huygens_deviation.eeg_window_dataset import _envelope


class LemonPropagationWindowDataset(Dataset):
    """Same sample contract as ``EEGHuygensWindowDataset``, independent LEMON cohort."""

    def __init__(
        self,
        data_dir: str | Path = "external_data/eeg_lemon",
        max_epochs: Optional[int] = 128,
        max_subjects: Optional[int] = 40,
        sample_rate: int = 128,
        epoch_sec: float = 2.0,
        seq_len: Optional[int] = 80,
        scalp_radius: float = 0.1,
        envelope_win: int = 5,
        seed: int = 42,
        eyes: str = "EO",  # EO or EC
        epochs_per_subject: int = 4,
    ):
        self.channel_names = AHEPA_19
        self.scalp_radius = float(scalp_radius)
        self.envelope_win = int(envelope_win)
        self.seq_len = seq_len
        self.sample_rate = int(sample_rate)
        self.dt_sec = 1.0 / float(self.sample_rate)
        self.eyes = eyes.upper()

        xyz = electrode_xyz(self.channel_names)
        chord = pairwise_chord_distance(xyz)
        self.dist_ij = torch.from_numpy(chord * self.scalp_radius)
        src = xyz[list(self.channel_names).index("Cz")]
        self.dist_src = torch.from_numpy(
            (np.linalg.norm(xyz - src[None, :], axis=1) * self.scalp_radius).astype(np.float32)
        )

        root = Path(data_dir)
        subjects = list_lemon_subjects(root)
        rng = np.random.default_rng(seed)
        if max_subjects is not None and len(subjects) > int(max_subjects):
            idx = rng.choice(len(subjects), size=int(max_subjects), replace=False)
            subjects = [subjects[i] for i in sorted(idx.tolist())]

        self.samples: list[dict] = []
        for sub in subjects:
            path = sub.eo_path if self.eyes == "EO" else sub.ec_path
            if path is None:
                path = sub.eo_path or sub.ec_path
            if path is None or not Path(path).exists():
                continue
            try:
                epochs, _sf = load_lemon_ahepa19(
                    Path(path),
                    target_sfreq=float(sample_rate),
                    epoch_sec=float(epoch_sec),
                    max_epochs=int(epochs_per_subject),
                )
            except Exception:
                continue
            for ei in range(epochs.shape[0]):
                self.samples.append(
                    {
                        "x_raw": epochs[ei],
                        "subject_id": sub.subject_id,
                        "epoch_index": ei,
                        "path": str(path),
                    }
                )

        if not self.samples:
            raise FileNotFoundError(
                f"No LEMON windows under {root}. Expected eeg/preprocessed/*_{self.eyes}.set"
            )
        if max_epochs is not None and len(self.samples) > int(max_epochs):
            pick = rng.choice(len(self.samples), size=int(max_epochs), replace=False)
            self.samples = [self.samples[i] for i in sorted(pick.tolist())]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        rec = self.samples[idx]
        env = _envelope(rec["x_raw"], self.envelope_win)
        if self.seq_len is not None and env.shape[1] > int(self.seq_len):
            t0 = (env.shape[1] - int(self.seq_len)) // 2
            env = env[:, t0 : t0 + int(self.seq_len)]
        elif self.seq_len is not None and env.shape[1] < int(self.seq_len):
            pad = np.zeros((env.shape[0], int(self.seq_len)), dtype=np.float32)
            pad[:, : env.shape[1]] = env
            env = pad
        c = env.shape[0]
        sid = f"{rec['subject_id']}_e{rec['epoch_index']}"
        return {
            "x": torch.from_numpy(env),
            "dist_ij_km": self.dist_ij.clone(),
            "dist_src_km": self.dist_src.clone(),
            "dt_sec": torch.tensor(self.dt_sec, dtype=torch.float32),
            "p_rel_sec": torch.zeros(c, dtype=torch.float32),
            "n_stations": int(c),
            "source_id": sid,
            "subject_id": rec["subject_id"],
            "clinical_group": "LEMON",
            "label": 0,
            "station_mask": torch.ones(c, dtype=torch.bool),
        }
