#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Classical baselines on REASSEMBLE continuous streams (dev = val files only).

  python studies/cross_domain/reassemble_baselines.py --split val
  python studies/cross_domain/reassemble_baselines.py --split test   # only after model selection
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hnf.reassemble_dataset import FS, carve_val, load_recording, load_split_names, build_catalog  # noqa: E402
from studies.cross_domain.reassemble_eval import (  # noqa: E402
    cusum_detector,
    eval_stream,
    grip_release_detector,
    peak_picks,
)


def force_onset(x_force: np.ndarray, thr: float, fs: float = FS, min_sep_s: float = 0.5) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    f = uniform_filter1d(np.linalg.norm(x_force, axis=0), max(1, int(0.02 * fs)))
    kb = max(1, int(1.0 * fs))
    # causal past-mean baseline
    csum = np.cumsum(np.concatenate([[0.0], f]))
    base = np.empty_like(f)
    for i in range(len(f)):
        a = max(0, i - kb)
        base[i] = (csum[i] - csum[a]) / max(i - a, 1)
    res = np.abs(f - base)
    return peak_picks(res, thr, min_sep_s, fs)


def run_classical(names: list[str], thr: float, cusum_thr: float) -> dict:
    catalog = build_catalog(names)
    pred_thr, pred_cusum, pred_grip = {}, {}, {}
    for n in names:
        rec = load_recording(n)
        # force = first 3 channels
        force, grip = rec["x"][:3], rec["x"][6:8]
        pred_thr[n] = {"contact": force_onset(force, thr), "lift": np.zeros(0)}
        pred_cusum[n] = {"contact": cusum_detector(force, thr=cusum_thr, fs=FS), "lift": np.zeros(0)}
        # release control: grip detector scored against release labels via contact key unused
        pred_grip[n] = {"contact": np.zeros(0), "lift": np.zeros(0), "release": grip_release_detector(grip, fs=FS)}
    out = {
        "force_thr": eval_stream(pred_thr, catalog, classes=("contact",)),
        "cusum": eval_stream(pred_cusum, catalog, classes=("contact",)),
        "grip_release": eval_stream(
            {n: {"release": pred_grip[n]["release"]} for n in names},
            [{**c, "events": {**c["events"]}} for c in catalog],
            classes=("release",),
        ),
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test", "train"], default="val")
    p.add_argument("--thr", type=float, default=1.0)
    p.add_argument("--cusum-thr", type=float, default=5.0)
    p.add_argument("--out", type=Path, default=Path("outputs/reassemble/baselines_val.json"))
    a = p.parse_args()
    train = load_split_names("train")
    tr, va = carve_val(train, seed=0)
    names = {"val": va, "train": tr, "test": load_split_names("test")}[a.split]
    print(f"[baselines] split={a.split} n={len(names)} thr={a.thr}", flush=True)
    # small thr grid on val only for selection disclosure
    if a.split == "val":
        grid = {}
        for thr in (0.5, 1.0, 1.5, 2.0, 3.0):
            grid[str(thr)] = run_classical(names, thr, a.cusum_thr)["force_thr"]
        best_thr = max(grid, key=lambda k: grid[k]["by_tol"]["0.1"]["contact"]["f1"])
        print(f"[baselines] best force thr on val @0.1s: {best_thr}", flush=True)
        result = run_classical(names, float(best_thr), a.cusum_thr)
        result["selected_thr"] = float(best_thr)
        result["thr_grid"] = grid
    else:
        result = run_classical(names, a.thr, a.cusum_thr)
        result["selected_thr"] = a.thr
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    for name, block in result.items():
        if name in ("selected_thr", "thr_grid"):
            continue
        c = block["by_tol"]["0.1"]
        cls = "contact" if "contact" in c else "release"
        m = c[cls]
        print(
            f"  {name:14s} {cls} @0.1s  P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} fp/h={m['fp_per_hour']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
