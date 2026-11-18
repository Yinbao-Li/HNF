# -*- coding: utf-8 -*-
"""Hard physics observation builders for HDD (reverb / response / second event / emergent).

GT remains the primary event waveform s; y is a structured corruption of s
(+ optional STEAD sensor noise).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from hnf.robust_aug import (
    add_real_noise,
    add_reverb,
    add_second_event,
    emergent_onset,
    response_variation,
)


def _to_ct(x_tc: np.ndarray) -> np.ndarray:
    """(T,C) → (C,T)."""
    return np.ascontiguousarray(x_tc.T.astype(np.float32))


def _to_tc(x_ct: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x_ct.T.astype(np.float32))


def corrupt_one(
    s_tc: np.ndarray,
    p_idx: int,
    s_idx: int,
    rng: np.random.Generator,
    *,
    other_tc: Optional[np.ndarray] = None,
    other_p: int = -1,
    other_s: int = -1,
    noise_ct: Optional[np.ndarray] = None,
    snr_db: Optional[float] = None,
    ops: Optional[Sequence[str]] = None,
    n_ops: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Corrupt one event. Returns (y_tc, applied_ops)."""
    w = _to_ct(s_tc)
    p = int(p_idx) if p_idx is not None and int(p_idx) >= 0 else None
    s = int(s_idx) if s_idx is not None and int(s_idx) >= 0 else None
    pool = list(ops) if ops is not None else ["reverb", "response", "emergent", "second_event"]
    rng.shuffle(pool)
    chosen = pool[: max(1, min(n_ops, len(pool)))]
    applied: list[str] = []
    for op in chosen:
        if op == "reverb":
            w = add_reverb(w, rng)
            applied.append(op)
        elif op == "response":
            w = response_variation(w, rng)
            applied.append(op)
        elif op == "emergent":
            w = emergent_onset(w, p, rng)
            applied.append(op)
        elif op == "second_event" and other_tc is not None and other_p is not None and int(other_p) >= 0:
            w2 = _to_ct(other_tc)
            out = add_second_event(
                w, p, s, w2, int(other_p), int(other_s) if int(other_s) >= 0 else None, rng
            )
            if out is not None:
                w = out[0]
                applied.append(op)
    if noise_ct is not None and snr_db is not None:
        nz = noise_ct[:, : w.shape[-1]].astype(np.float32)
        w = add_real_noise(w, p, nz, float(snr_db))
        applied.append(f"noise@{snr_db:.1f}")
    return _to_tc(w), applied


def corrupt_batch(
    s_btc: torch.Tensor,
    p_idx: torch.Tensor,
    s_idx: torch.Tensor,
    *,
    noise_btc: Optional[torch.Tensor] = None,
    snr_db: Optional[torch.Tensor] = None,
    seed: int = 0,
    n_ops: int = 2,
    add_sensor_noise: bool = True,
) -> torch.Tensor:
    """Batch (B,T,C) → corrupted y (B,T,C). Uses rolled batch as second-event donors."""
    b = s_btc.size(0)
    s_np = s_btc.detach().cpu().numpy()
    p_np = p_idx.detach().cpu().numpy().astype(np.int64)
    s_np_idx = s_idx.detach().cpu().numpy().astype(np.int64)
    nz_np = None if noise_btc is None else noise_btc.detach().cpu().numpy()
    snr_np = None if snr_db is None else snr_db.detach().cpu().numpy()
    out = np.empty_like(s_np)
    for i in range(b):
        rng = np.random.default_rng(seed + i * 10007)
        j = (i + 1) % b
        snr = None
        nz_ct = None
        if add_sensor_noise and nz_np is not None and snr_np is not None:
            snr = float(snr_np[i])
            nz_ct = _to_ct(nz_np[i])
        y_i, _ = corrupt_one(
            s_np[i],
            int(p_np[i]),
            int(s_np_idx[i]),
            rng,
            other_tc=s_np[j],
            other_p=int(p_np[j]),
            other_s=int(s_np_idx[j]),
            noise_ct=nz_ct,
            snr_db=snr,
            n_ops=n_ops,
        )
        out[i] = y_i
    return torch.from_numpy(out).to(device=s_btc.device, dtype=s_btc.dtype)
