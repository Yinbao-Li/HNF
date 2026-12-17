"""DANDI:000458 trial dataset for STEAD-style stim-onset picking.

Each electrical-stimulation trial is a multichannel EEG snippet centred on a
known cortical stim onset — the direct EEG analog of STEAD P-phase picking.

Panel format (from ``studies/cross_domain/build_dandi458_trial_panel.py``):
  - ``trials.csv`` with subject, state, snippet_index, npz_file, rate, pre_sec
  - ``snippets/*.npz`` with ``snippets`` (N, T, C) and ``xyz`` (C, 3)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from hnf.stead_picking_dataset import gaussian_pick_label


class DANDIPickingDataset(Dataset):
    """Trial-level dataset compatible with ``STEADHNFPickingModel`` batch keys."""

    def __init__(
        self,
        panel_dir: str | Path,
        *,
        split: str = "train",
        test_subject: Optional[str] = None,
        seq_len: Optional[int] = None,
        label_sigma_sec: float = 0.01,
        seed: int = 42,
        augment: bool = False,
        max_trials: Optional[int] = None,
        synth_if_empty: bool = True,
    ):
        if split not in {"train", "test", "all"}:
            raise ValueError(f"split must be train|test|all, got {split!r}")
        self.panel_dir = Path(panel_dir)
        self.split = split
        self.test_subject = str(test_subject) if test_subject is not None else None
        self.seed = seed
        self.augment = augment and split == "train"

        df, cache = self._load_panel(synth_if_empty=synth_if_empty)
        if test_subject is not None:
            if split == "train":
                df = df[df["subject"] != test_subject]
            elif split == "test":
                df = df[df["subject"] == test_subject]
        if max_trials is not None and len(df) > max_trials:
            df = df.sample(n=max_trials, random_state=seed).reset_index(drop=True)

        self.df = df.reset_index(drop=True)
        self._cache = cache
        if len(self.df) == 0:
            raise RuntimeError(f"Empty DANDI panel split={split} test_subject={test_subject}")

        row0 = self._load_snippet(0)
        self.n_channels = int(row0.shape[1])
        self.native_len = int(row0.shape[0])
        self.epoch_sec = float(self.df.iloc[0]["pre_sec"] + self.df.iloc[0]["post_sec"])
        self.sample_rate = float(self.df.iloc[0]["rate"])
        self.seq_len = int(seq_len) if seq_len is not None else self.native_len
        self.label_sigma_samples = max(
            1.0, float(label_sigma_sec) * self.seq_len / max(self.epoch_sec, 1e-6)
        )

    @staticmethod
    def _synth_panel(n_subj: int = 4, n_trials: int = 48, C: int = 30, T: int = 275, seed: int = 0):
        """Minimal toy panel when no NWB is present (smoke / CI)."""
        rng = np.random.default_rng(seed)
        rate = T / 0.55
        rows = []
        snippets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        pre_sec, post_sec = 0.05, 0.5
        onset = int(round(pre_sec * rate))
        for s in range(n_subj):
            sid = f"toy{s}"
            xyz = rng.normal(size=(C, 3)).astype(np.float64)
            snips = []
            for i in range(n_trials // n_subj):
                state = ["awake", "anesthesia", "recovery"][i % 3]
                t = np.arange(T) / rate
                stim = np.exp(-0.5 * ((t - pre_sec) / 0.008) ** 2)
                field = np.zeros((T, C), dtype=np.float32)
                for c in range(C):
                    delay = 0.002 * c
                    resp = np.exp(-3.0 * np.maximum(t - pre_sec - delay, 0))
                    field[:, c] = stim * resp
                field += 0.05 * rng.normal(size=field.shape).astype(np.float32)
                field = (field - field.mean(0)) / (field.std(0) + 1e-6)
                snips.append(field)
                rows.append(
                    {
                        "subject": sid,
                        "state": state,
                        "npz_file": f"{sid}.npz",
                        "snippet_index": len(snips) - 1,
                        "rate": rate,
                        "pre_sec": pre_sec,
                        "post_sec": post_sec,
                        "n_channels": C,
                        "stim_time": float(pre_sec),
                    }
                )
            snippets[f"{sid}.npz"] = (np.stack(snips), xyz)
        return pd.DataFrame(rows), snippets

    def _load_panel(self, synth_if_empty: bool) -> tuple[pd.DataFrame, dict]:
        csv = self.panel_dir / "trials.csv"
        snip_dir = self.panel_dir / "snippets"
        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if csv.exists() and snip_dir.exists():
            df = pd.read_csv(csv)
            df["subject"] = df["subject"].astype(str)
            for npz_name in df["npz_file"].unique():
                z = np.load(snip_dir / npz_name)
                cache[npz_name] = (z["snippets"], z["xyz"])
            if len(df):
                return df, cache
        if synth_if_empty:
            return self._synth_panel()
        raise FileNotFoundError(f"No panel at {self.panel_dir}; run build_dandi458_trial_panel.py")

    def _load_snippet(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        snips, _ = self._cache[row["npz_file"]]
        return np.asarray(snips[int(row["snippet_index"])], dtype=np.float32)

    def subjects(self) -> list[str]:
        return sorted(self.df["subject"].unique())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        x_np = self._load_snippet(idx)  # (T, C)
        x = torch.from_numpy(x_np)
        if x.shape[0] != self.seq_len:
            x = F.interpolate(
                x.transpose(0, 1).unsqueeze(0),
                size=self.seq_len,
                mode="linear",
                align_corners=False,
            ).squeeze(0).transpose(0, 1)

        scale = self.seq_len / max(self.native_len, 1)
        pre_sec = float(row["pre_sec"])
        onset_native = int(round(pre_sec * float(row["rate"])))
        p_idx = min(self.seq_len - 1, max(0, int(round(onset_native * scale))))

        if self.augment:
            rng = np.random.default_rng(self.seed + idx * 9973)
            if rng.random() < 0.5:
                amp = float(rng.uniform(0.7, 1.4))
                x = x * amp
            shift = int(rng.integers(-3, 4))
            if shift:
                x = torch.roll(x, shifts=shift, dims=0)
                p_idx = p_idx + shift
                p_idx = min(self.seq_len - 1, max(0, p_idx))

        t = torch.linspace(0.0, self.epoch_sec, self.seq_len, dtype=torch.float32).unsqueeze(-1)
        p_target = gaussian_pick_label(p_idx, self.seq_len, self.label_sigma_samples)
        s_target = torch.zeros(self.seq_len, dtype=torch.float32)

        return {
            "x": x,
            "t": t,
            "det": torch.tensor(1.0, dtype=torch.float32),
            "p_idx": torch.tensor(p_idx, dtype=torch.long),
            "s_idx": torch.tensor(-1, dtype=torch.long),
            "p_valid": torch.tensor(1.0, dtype=torch.float32),
            "s_valid": torch.tensor(0.0, dtype=torch.float32),
            "p_target": p_target,
            "s_target": s_target,
            "subject": str(row["subject"]),
            "state": str(row.get("state", "unknown")),
            "source_distance_km": torch.tensor(float("nan"), dtype=torch.float32),
            "source_depth_km": torch.tensor(float("nan"), dtype=torch.float32),
        }


def loao_splits(panel_dir: str | Path) -> list[dict]:
    """Leave-one-animal-out splits from panel SUMMARY or inferred subjects."""
    panel_dir = Path(panel_dir)
    summary_path = panel_dir / "SUMMARY.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        splits = summary.get("loao_splits", [])
        for sp in splits:
            sp["test_subject"] = str(sp["test_subject"])
            sp["train_subjects"] = [str(s) for s in sp["train_subjects"]]
        return splits
    ds = DANDIPickingDataset(panel_dir, split="all", synth_if_empty=True)
    subjects = ds.subjects()
    return [
        {
            "test_subject": s,
            "train_subjects": [x for x in subjects if x != s],
            "n_test_trials": int((ds.df["subject"] == s).sum()),
        }
        for s in subjects
    ]
