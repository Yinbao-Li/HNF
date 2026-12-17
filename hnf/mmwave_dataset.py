"""mmWave datasets aligned with STEAD Huygens picking and regime ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from hnf.mmwave_synth import make_mmwave_picking_trial, simulate_mmwave_regime_window
from hnf.stead_picking_dataset import gaussian_pick_label


class MmWavePickingDataset(Dataset):
    """Slow-time × virtual-channel trials with known first-path onset."""

    def __init__(
        self,
        *,
        n_trials: int = 256,
        t_steps: int = 128,
        n_channels: int = 16,
        label_sigma_sec: float = 0.004,
        pre_sec: float = 0.02,
        chirp_period_sec: float = 0.04,
        seed: int = 42,
        augment: bool = False,
    ):
        self.t_steps = int(t_steps)
        self.n_channels = int(n_channels)
        self.epoch_sec = float(chirp_period_sec)
        self.label_sigma_samples = max(
            1.0, label_sigma_sec * self.t_steps / max(self.epoch_sec, 1e-6)
        )
        self.augment = augment
        self.seed = seed
        self.trials = [
            make_mmwave_picking_trial(
                t_steps=t_steps,
                n_channels=n_channels,
                seed=seed + i * 9973,
                pre_sec=pre_sec,
                chirp_period_sec=chirp_period_sec,
            )
            for i in range(n_trials)
        ]

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> dict:
        tr = self.trials[idx]
        x = torch.from_numpy(tr["x"].copy())
        p_idx = int(tr["p_idx"])
        if self.augment:
            rng = np.random.default_rng(self.seed + idx)
            x = x * float(rng.uniform(0.7, 1.4))
            shift = int(rng.integers(-2, 3))
            if shift:
                x = torch.roll(x, shifts=shift, dims=0)
                p_idx = int(np.clip(p_idx + shift, 0, self.t_steps - 1))

        t = torch.linspace(0.0, self.epoch_sec, self.t_steps, dtype=torch.float32).unsqueeze(-1)
        p_target = gaussian_pick_label(p_idx, self.t_steps, self.label_sigma_samples)
        return {
            "x": x,
            "t": t,
            "det": torch.tensor(1.0, dtype=torch.float32),
            "p_idx": torch.tensor(p_idx, dtype=torch.long),
            "s_idx": torch.tensor(-1, dtype=torch.long),
            "p_valid": torch.tensor(1.0, dtype=torch.float32),
            "s_valid": torch.tensor(0.0, dtype=torch.float32),
            "p_target": p_target,
            "s_target": torch.zeros(self.t_steps, dtype=torch.float32),
            "path_delays_sec": tr["path_delays_sec"],
        }


class MmWaveRegimeDataset(Dataset):
    """Windows for unified regime ablation (same keys as STEAD event samples)."""

    def __init__(
        self,
        *,
        n_windows: int = 20,
        gt_regime: str = "wave",
        seed: int = 0,
        n_nodes: int = 24,
        t_steps: int = 64,
    ):
        self.samples = [
            simulate_mmwave_regime_window(
                gt_regime,
                n_nodes=n_nodes,
                t_steps=t_steps,
                seed=seed + i,
            )
            for i in range(n_windows)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]
