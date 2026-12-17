# -*- coding: utf-8 -*-
"""Continuous-stream onset metrics for REASSEMBLE (greedy match within tolerance)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def peak_picks(prob: np.ndarray, thr: float, min_sep_s: float, fs: float) -> np.ndarray:
    """Non-maximum suppression peaks above thr; returns times in seconds."""
    min_sep = max(1, int(round(min_sep_s * fs)))
    idx = np.flatnonzero(prob >= thr)
    if idx.size == 0:
        return np.zeros(0, dtype=np.float64)
    order = idx[np.argsort(prob[idx])[::-1]]
    kept = []
    taken = np.zeros(len(prob), dtype=bool)
    for i in order:
        lo, hi = max(0, i - min_sep), min(len(prob), i + min_sep + 1)
        if taken[lo:hi].any():
            continue
        kept.append(i)
        taken[lo:hi] = True
    return np.sort(np.asarray(kept, dtype=np.float64)) / fs


def match_counts(pred: np.ndarray, gt: np.ndarray, tol_s: float) -> tuple[int, int, int]:
    """Greedy nearest-neighbour match. Returns tp, fp, fn."""
    if len(gt) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(gt)
    used = np.zeros(len(gt), dtype=bool)
    tp = 0
    for p in pred:
        d = np.abs(gt - p)
        j = int(np.argmin(d))
        if not used[j] and d[j] <= tol_s:
            used[j] = True
            tp += 1
    fp = len(pred) - tp
    fn = int((~used).sum())
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def eval_stream(
    preds_by_rec: dict[str, dict[str, np.ndarray]],
    catalog: list[dict],
    *,
    tols: tuple[float, ...] = (0.1, 0.2, 0.5),
    classes: tuple[str, ...] = ("contact", "lift"),
) -> dict:
    """preds_by_rec[name][cls] = array of pick times (s from recording start)."""
    hours = sum(c["dur_s"] for c in catalog) / 3600.0
    out: dict = {"hours": hours, "by_tol": {}}
    cat = {c["name"]: c for c in catalog}
    for tol in tols:
        row = {}
        for cls in classes:
            tp = fp = fn = 0
            for name, preds in preds_by_rec.items():
                t, f, n = match_counts(preds.get(cls, np.zeros(0)), np.asarray(cat[name]["events"][cls]), tol)
                tp += t
                fp += f
                fn += n
            m = prf(tp, fp, fn)
            m["fp_per_hour"] = fp / max(hours, 1e-9)
            row[cls] = m
        out["by_tol"][str(tol)] = row
    return out


def force_threshold_detector(
    x_1khz_force: np.ndarray,
    *,
    thr: float = 1.0,
    fs: float = 100.0,
    smooth_s: float = 0.02,
    base_s: float = 1.0,
    min_sep_s: float = 0.5,
) -> np.ndarray:
    """|F| residual vs causal baseline; peaks → contact-like onsets. x: (3, T) at fs."""
    from scipy.ndimage import uniform_filter1d

    f = np.linalg.norm(x_1khz_force, axis=0)
    k = max(1, int(round(smooth_s * fs)))
    f = uniform_filter1d(f, k)
    kb = max(1, int(round(base_s * fs)))
    # causal baseline: mean of past base_s (shifted)
    csum = np.cumsum(f)
    base = np.empty_like(f)
    base[:kb] = f[:kb].mean()
    base[kb:] = (csum[kb - 1 : -1] - np.concatenate([[0.0], csum[: -kb - 1]])) / kb
    # fix: simpler rolling mean of past
    pad = np.pad(f, (kb, 0), mode="edge")
    base = uniform_filter1d(pad, kb)[: len(f)]
    # use delayed baseline (past only)
    base = np.concatenate([np.full(kb, f[:kb].mean()), uniform_filter1d(f, kb)[:-kb]])
    res = np.abs(f - base)
    return peak_picks(res / max(thr, 1e-6), 1.0, min_sep_s, fs)


def cusum_detector(
    x_force: np.ndarray,
    *,
    drift: float = 0.3,
    thr: float = 5.0,
    fs: float = 100.0,
    min_sep_s: float = 0.5,
) -> np.ndarray:
    """Two-sided CUSUM on |F| first difference."""
    f = np.linalg.norm(x_force, axis=0)
    d = np.diff(f, prepend=f[0])
    s_pos = np.zeros_like(d)
    s_neg = np.zeros_like(d)
    for i in range(1, len(d)):
        s_pos[i] = max(0.0, s_pos[i - 1] + d[i] - drift)
        s_neg[i] = max(0.0, s_neg[i - 1] - d[i] - drift)
    score = np.maximum(s_pos, s_neg) / thr
    return peak_picks(score, 1.0, min_sep_s, fs)


def grip_release_detector(
    grip: np.ndarray,
    *,
    fs: float = 100.0,
    min_sep_s: float = 0.4,
    thr: float = 0.002,
) -> np.ndarray:
    """Gripper opening onset (sum of jaw positions rising). grip: (2, T) or (T,)."""
    g = grip.sum(0) if grip.ndim == 2 else grip
    dg = np.diff(g, prepend=g[0])
    # positive velocity above thr
    return peak_picks((dg / thr).clip(0), 1.0, min_sep_s, fs)
