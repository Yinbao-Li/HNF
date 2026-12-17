# -*- coding: utf-8 -*-
"""REASSEMBLE joint-chunk behaviour cloning dataset (Direction 1).

Predict future Δq (and Δgrip) from a short proprioceptive (+F/T) history.
Requires npz with joint_pos (run studies/cross_domain/reassemble_backfill_joint_pos.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from hnf.reassemble_dataset import FS, ROOT, carve_val, load_split_names

# work at 50 Hz for speed (from 100 Hz stored)
DECIM = 2
FS_A = FS / DECIM  # 50


def names_with_joint_pos(names: list[str]) -> list[str]:
    out = []
    for n in names:
        p = ROOT / "npz" / f"{n}.npz"
        if p.exists() and "joint_pos" in np.load(p).files:
            out.append(n)
    return out


def load_action_rec(name: str) -> dict:
    z = np.load(ROOT / "npz" / f"{name}.npz")
    if "joint_pos" not in z.files:
        raise KeyError(f"{name}: missing joint_pos")
    # stack @ 100 Hz then decimate
    q = np.asarray(z["joint_pos"], dtype=np.float32)[:, ::DECIM]
    qd = np.asarray(z["joint_vel"], dtype=np.float32)[:, ::DECIM]
    tau = np.asarray(z["joint_eff"], dtype=np.float32)[:, ::DECIM]
    g = np.concatenate(
        [
            np.asarray(z["force"], dtype=np.float32)[:, ::DECIM],
            np.asarray(z["torque"], dtype=np.float32)[:, ::DECIM],
            np.asarray(z["grip_pos"], dtype=np.float32)[:, ::DECIM],
        ],
        axis=0,
    )
    joint = np.stack([q, qd, tau], axis=-1)  # (J,T,3)
    joint = np.transpose(joint, (1, 0, 2))    # (T,J,3)
    glob = g.T  # (T,8)
    return {"name": name, "joint": joint, "glob": glob, "n": joint.shape[0]}


class ReassembleActionDataset(Dataset):
    def __init__(
        self,
        names: list[str],
        *,
        hist: int = 100,
        act: int = 25,
        samples_per_epoch: int = 0,
        augment: bool = False,
        seed: int = 0,
        cache: dict | None = None,
        stride: int = 5,
    ):
        self.hist = int(hist)
        self.act = int(act)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        self.samples_per_epoch = int(samples_per_epoch)
        self.cache = cache if cache is not None else {}
        self.index: list[tuple[str, int]] = []  # (name, t0) where prediction starts at t0+hist
        need = hist + act
        for n in names:
            rec = self._rec(n)
            for t0 in range(0, rec["n"] - need + 1, stride):
                self.index.append((n, t0))
        if not self.index:
            raise RuntimeError("no action windows; backfill joint_pos first")

    def _rec(self, name: str) -> dict:
        if name not in self.cache:
            self.cache[name] = load_action_rec(name)
        return self.cache[name]

    def set_epoch(self, e: int):
        self.epoch = int(e)

    def __len__(self):
        if self.augment and self.samples_per_epoch > 0:
            return self.samples_per_epoch
        return len(self.index)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        if self.augment and self.samples_per_epoch > 0:
            name, t0 = self.index[int(rng.integers(len(self.index)))]
        else:
            name, t0 = self.index[idx]
        rec = self._rec(name)
        h, a = self.hist, self.act
        jh = rec["joint"][t0 : t0 + h].copy()
        gh = rec["glob"][t0 : t0 + h].copy()
        q0 = rec["joint"][t0 + h - 1, :, 0]  # current q
        q_fut = rec["joint"][t0 + h : t0 + h + a, :, 0]
        g0 = rec["glob"][t0 + h - 1, 6:8]
        g_fut = rec["glob"][t0 + h : t0 + h + a, 6:8]
        dq = (q_fut - q0[None, :]).astype(np.float32)
        dg = (g_fut - g0[None, :]).astype(np.float32)

        # normalize history per-channel within window
        def zscore(x, axes):
            m = x.mean(axis=axes, keepdims=True)
            s = x.std(axis=axes, keepdims=True).clip(1e-6)
            return ((x - m) / s).astype(np.float32)

        jh = zscore(jh, (0,))
        gh = zscore(gh, (0,))
        if self.augment and rng.random() < 0.3:
            jh = jh + rng.normal(0, 0.02, jh.shape).astype(np.float32)
            gh = gh + rng.normal(0, 0.02, gh.shape).astype(np.float32)

        qvel0 = rec["joint"][t0 + h - 1, :, 1].astype(np.float32)
        return {
            "joint_hist": torch.from_numpy(jh),
            "global_hist": torch.from_numpy(gh),
            "action_dq": torch.from_numpy(dq),
            "action_grip": torch.from_numpy(dg),
            "qvel0": torch.from_numpy(qvel0),
        }
