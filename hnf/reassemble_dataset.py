# -*- coding: utf-8 -*-
"""REASSEMBLE multi-class onset windows at 100 Hz.

Classes mapped onto the existing dual-head picker:
  p / contact  ← Approach → Align
  s / lift     ← Grasp → Lift
Release (* → Release) is kept in the catalog for classical baselines only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path("data/reassemble")
FS_SRC = 1000.0
FS = 100.0
DECIM = int(FS_SRC // FS)
CHANNELS = ("force", "torque", "grip_pos")  # 3+3+2 = 8
CONTACT = ("Approach", "Align")
LIFT = ("Grasp", "Lift")


def _gauss(centers: np.ndarray, T: int, sigma: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float32)
    out = np.zeros(T, dtype=np.float32)
    for c in centers:
        if 0 <= c < T:
            out = np.maximum(out, np.exp(-0.5 * ((t - c) / sigma) ** 2))
    return out


def load_split_names(split: str) -> list[str]:
    return (ROOT / f"splits/{split}_split1.txt").read_text().split()


def carve_val(train_names: list[str], frac: float = 0.15, seed: int = 0) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    names = list(train_names)
    rng.shuffle(names)
    n_val = max(1, int(round(len(names) * frac)))
    return sorted(names[n_val:]), sorted(names[:n_val])


def events_from_segments(segs: list[dict], t0: float) -> dict[str, list[float]]:
    """Absolute times (seconds from recording t0) for each class."""
    out = {"contact": [], "lift": [], "release": []}
    for s in segs:
        low = s.get("low") or []
        for a, b in zip(low, low[1:]):
            t = float(b["start"]) - t0
            key = (a["text"], b["text"])
            if key == CONTACT:
                out["contact"].append(t)
            elif key == LIFT:
                out["lift"].append(t)
            if b["text"] == "Release":
                out["release"].append(t)
    for k in out:
        out[k] = sorted(out[k])
    return out


def load_recording(name: str) -> dict:
    z = np.load(ROOT / "npz" / f"{name}.npz")
    segs = json.loads((ROOT / "npz" / f"{name}_segments.json").read_text())
    t0 = float(z["t0"])
    # downsample by block-mean (anti-alias lite) then stack channels → (C, T)
    parts = []
    for key in CHANNELS:
        x = np.asarray(z[key], dtype=np.float32)  # (C, T_src)
        n = (x.shape[1] // DECIM) * DECIM
        x = x[:, :n].reshape(x.shape[0], -1, DECIM).mean(axis=-1)
        parts.append(x)
    x = np.concatenate(parts, axis=0)  # (8, T)
    return {"name": name, "x": x, "t0": t0, "fs": FS, "events": events_from_segments(segs, t0)}


def build_catalog(names: list[str]) -> list[dict]:
    cat = []
    for n in names:
        rec = load_recording(n)
        dur = rec["x"].shape[1] / FS
        cat.append(
            {
                "name": n,
                "dur_s": dur,
                "n_contact": len(rec["events"]["contact"]),
                "n_lift": len(rec["events"]["lift"]),
                "n_release": len(rec["events"]["release"]),
                "events": rec["events"],
            }
        )
    return cat


class ReassembleOnsetDataset(Dataset):
    """Windowed samples for dual-head (contact=p, lift=s) training / val."""

    def __init__(
        self,
        names: list[str],
        *,
        seq_len: int = 800,
        duration_sec: float = 8.0,
        label_sigma_sec: float = 0.15,
        margin_sec: float = 1.0,
        noise_frac: float = 0.25,
        samples_per_epoch: int = 0,
        augment: bool = False,
        seed: int = 0,
        cache: dict[str, dict] | None = None,
    ):
        self.names = list(names)
        self.T = int(seq_len)
        self.duration_sec = float(duration_sec)
        self.sigma = max(1.0, label_sigma_sec * FS)
        self.margin = int(round(margin_sec * FS))
        self.noise_frac = float(noise_frac)
        self.samples_per_epoch = int(samples_per_epoch)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        self.cache = cache if cache is not None else {}
        self.positives: list[tuple[str, str, float]] = []  # (name, class, t)
        for n in self.names:
            rec = self._rec(n)
            for cls in ("contact", "lift"):
                for t in rec["events"][cls]:
                    if self.margin / FS <= t <= rec["x"].shape[1] / FS - self.margin / FS:
                        self.positives.append((n, cls, float(t)))

    def _rec(self, name: str) -> dict:
        if name not in self.cache:
            self.cache[name] = load_recording(name)
        return self.cache[name]

    def set_epoch(self, e: int):
        self.epoch = int(e)

    def __len__(self):
        if self.augment and self.samples_per_epoch > 0:
            return self.samples_per_epoch
        return max(len(self.positives), 1)

    def _norm(self, x: np.ndarray) -> np.ndarray:
        # per-channel z-score within the window
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True).clip(1e-6)
        return ((x - mu) / sd).astype(np.float32)

    def _window_at(self, rec: dict, start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = self.T
        x = rec["x"]
        end = start + T
        if start < 0 or end > x.shape[1]:
            pad_l, pad_r = max(0, -start), max(0, end - x.shape[1])
            lo, hi = max(0, start), min(x.shape[1], end)
            seg = x[:, lo:hi]
            seg = np.pad(seg, ((0, 0), (pad_l, pad_r)), mode="edge")
        else:
            seg = x[:, start:end]
        t0 = start / FS
        c = np.array([t * FS - start for t in rec["events"]["contact"]], dtype=np.float32)
        l = np.array([t * FS - start for t in rec["events"]["lift"]], dtype=np.float32)
        c = c[(c >= 0) & (c < T)]
        l = l[(l >= 0) & (l < T)]
        return self._norm(seg), c, l

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        T, m = self.T, self.margin
        take_noise = self.augment and rng.random() < self.noise_frac
        if take_noise or not self.positives:
            name = self.names[int(rng.integers(len(self.names)))]
            rec = self._rec(name)
            nT = rec["x"].shape[1]
            for _ in range(40):
                start = int(rng.integers(0, max(1, nT - T)))
                _, c, l = self._window_at(rec, start)
                if len(c) == 0 and len(l) == 0:
                    break
            else:
                start = int(rng.integers(0, max(1, nT - T)))
            seg, c, l = self._window_at(rec, start)
        else:
            if self.augment:
                name, cls, t = self.positives[int(rng.integers(len(self.positives)))]
            else:
                name, cls, t = self.positives[idx % len(self.positives)]
            rec = self._rec(name)
            # place event uniformly in [margin, T-margin]
            pos = int(rng.integers(m, T - m)) if self.augment else T // 2
            start = int(round(t * FS)) - pos
            seg, c, l = self._window_at(rec, start)

        if self.augment and rng.random() < 0.3:
            seg = seg + rng.normal(0, 0.05, seg.shape).astype(np.float32)
        if self.augment and rng.random() < 0.2:
            # random channel dropout
            ch = int(rng.integers(seg.shape[0]))
            seg[ch] = 0.0

        has_c, has_l = len(c) > 0, len(l) > 0
        return {
            "x": torch.from_numpy(seg.T.copy()),  # (T, C)
            "t": torch.linspace(0.0, self.duration_sec, T).unsqueeze(-1),
            "det": torch.tensor(float(has_c or has_l)),
            "p_target": torch.from_numpy(_gauss(c, T, self.sigma)),
            "s_target": torch.from_numpy(_gauss(l, T, self.sigma)),
            "p_idx": torch.tensor(int(c[0]) if has_c else -1),
            "s_idx": torch.tensor(int(l[0]) if has_l else -1),
            "p_valid": torch.tensor(float(has_c)),
            "s_valid": torch.tensor(float(has_l)),
            "p_mask": torch.tensor(1.0),
            "s_mask": torch.tensor(1.0),
        }
