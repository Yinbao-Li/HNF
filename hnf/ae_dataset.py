"""Laboratory acoustic-emission (AEsNet, Zenodo 14639594) onset-picking dataset.

Each trace is single-channel, 9000 samples (mostly 6.25 MHz) with one or more AE onsets
(``phase_index`` attr, all labelled "P"). Samples are used natively: with T=6000 and a nominal
60 s window, every ``*_sec`` hyper-parameter of the seismic pipeline maps to ``100 * sec`` samples.

A window of T samples is cut so that the first onset lands uniformly in [margin, T - margin];
whatever falls outside the trace is filled with an amplitude-matched real noise trace.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

MAX_PICKS = 16


def read_list(path: Path) -> list[str]:
    return [line.strip() for line in open(path) if line.strip() and line.strip() != "file_name"]


def load_traces(h5_path: Path, names: list[str], with_picks: bool):
    waves = np.zeros((len(names), 9000), dtype=np.float32)
    picks = []
    with h5py.File(h5_path, "r") as f:
        for i, n in enumerate(names):
            d = f[n]
            w = np.asarray(d[:], dtype=np.float32)
            waves[i, : min(9000, w.size)] = w[:9000]
            if with_picks:
                pi = np.atleast_1d(d.attrs["phase_index"]).astype(np.int64)
                picks.append(np.sort(pi[(pi >= 0) & (pi < 9000)]))
            else:
                picks.append(np.zeros(0, dtype=np.int64))
    return waves, picks


def gaussian(picks: np.ndarray, T: int, sigma: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float32)
    out = np.zeros(T, dtype=np.float32)
    for p in picks:
        out = np.maximum(out, np.exp(-0.5 * ((t - p) / sigma) ** 2))
    return out


class AEPickingDataset(Dataset):
    def __init__(
        self,
        h5_path: Path,
        event_names: list[str],
        noise_names: list[str],
        *,
        seq_len: int = 6000,
        label_sigma: float = 20.0,
        margin: int = 100,
        augment: bool = False,
        noise_frac: float = 0.2,
        samples_per_epoch: int = 0,
        seed: int = 0,
        aug_gauss_prob: float = 0.3,
        aug_real_noise_prob: float = 0.3,
        aug_polarity_prob: float = 0.5,
        noise_pool: tuple[np.ndarray, list] | None = None,
    ):
        self.T = int(seq_len)
        self.sigma = float(label_sigma)
        self.margin = int(margin)
        self.augment = augment
        self.seed = int(seed)
        self.aug_gauss_prob = aug_gauss_prob
        self.aug_real_noise_prob = aug_real_noise_prob
        self.aug_polarity_prob = aug_polarity_prob
        self.ev_w, self.ev_p = load_traces(h5_path, event_names, True)
        self.nz_w, _ = load_traces(h5_path, noise_names, False) if noise_names else (np.zeros((0, 9000), np.float32), [])
        # Filler/added noise comes from a pool that may differ from the evaluated noise traces.
        self.pool = noise_pool[0] if noise_pool is not None else self.nz_w
        self.n_ev, self.n_nz = len(self.ev_w), len(self.nz_w)
        self.noise_frac = noise_frac
        self.samples_per_epoch = int(samples_per_epoch)
        self.epoch = 0

    def __len__(self):
        return self.samples_per_epoch if self.augment and self.samples_per_epoch else self.n_ev + self.n_nz

    def set_epoch(self, e: int):
        self.epoch = int(e)

    def _noise_seg(self, rng, n: int, ref_std: float) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, np.float32)
        if len(self.pool) == 0:
            return rng.normal(0, ref_std, n).astype(np.float32)
        w = self.pool[rng.integers(len(self.pool))]
        s = int(rng.integers(0, 9000 - min(n, 9000) + 1))
        seg = np.resize(w[s:], n) if n > 9000 - s else w[s:s + n]
        seg = seg - seg.mean()
        return (seg * (ref_std / max(seg.std(), 1e-8))).astype(np.float32)

    def _cut(self, w: np.ndarray, picks: np.ndarray, rng):
        T, m = self.T, self.margin
        anchor = int(picks[0]) if len(picks) else int(rng.integers(0, 9000))
        start = anchor - int(rng.integers(m, T - m))
        pre = w[max(0, anchor - 600): max(1, anchor - 100)] if len(picks) else w
        ref_std = float(pre.std()) if pre.size > 20 else float(w.std())
        lo, hi = max(0, start), min(9000, start + T)
        seg = w[lo:hi]
        left, right = lo - start, (start + T) - hi
        x = np.concatenate([self._noise_seg(rng, left, ref_std), seg, self._noise_seg(rng, right, ref_std)])
        rel = picks - start
        return x.astype(np.float32), rel[(rel >= 0) & (rel < T)]

    def __getitem__(self, idx):
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, idx))
            is_noise = self.n_nz > 0 and rng.random() < self.noise_frac
            j = int(rng.integers(self.n_nz if is_noise else self.n_ev))
        else:
            rng = np.random.default_rng((self.seed, idx))
            is_noise = idx >= self.n_ev
            j = idx - self.n_ev if is_noise else idx
        w = self.nz_w[j] if is_noise else self.ev_w[j]
        picks = np.zeros(0, np.int64) if is_noise else self.ev_p[j]
        x, rel = self._cut(w, picks, rng)

        if self.augment:
            if rng.random() < self.aug_polarity_prob:
                x = -x
            sig = float(x.std()) + 1e-8
            if rng.random() < self.aug_real_noise_prob:
                snr = rng.uniform(0, 20)
                x = x + self._noise_seg(rng, self.T, sig / 10 ** (snr / 20))
            if rng.random() < self.aug_gauss_prob:
                snr = rng.uniform(5, 20)
                x = x + rng.normal(0, sig / 10 ** (snr / 20), self.T).astype(np.float32)

        x = (x - x.mean()) / max(float(x.std()), 1e-6)
        has = len(rel) > 0
        pk = np.full(MAX_PICKS, -1, np.int64)
        pk[: min(len(rel), MAX_PICKS)] = rel[:MAX_PICKS]
        p_target = gaussian(rel, self.T, self.sigma)
        return {
            "x": torch.from_numpy(x).unsqueeze(-1),
            "t": torch.linspace(0.0, 60.0, self.T).unsqueeze(-1),
            "det": torch.tensor(float(has)),
            "p_target": torch.from_numpy(p_target),
            "s_target": torch.zeros(self.T),
            "picks": torch.from_numpy(pk),
            "p_idx": torch.tensor(int(rel[0]) if has else -1),
            "s_idx": torch.tensor(-1),
            "p_valid": torch.tensor(float(has)),
            "s_valid": torch.tensor(0.0),
            "p_mask": torch.tensor(1.0),
            "s_mask": torch.tensor(0.0),
        }
