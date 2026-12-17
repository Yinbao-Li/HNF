#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Add joint_pos into existing REASSEMBLE npz files (re-stream h5, keep other arrays).

  python studies/cross_domain/reassemble_backfill_joint_pos.py --split all
  python studies/cross_domain/reassemble_backfill_joint_pos.py --split train --limit 30
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from studies.cross_domain.reassemble_fetch import FS, URL, ROOT, stream_member  # noqa: E402
from studies.medium_probes.remote_zip import HTTPRangeFile  # noqa: E402


def extract_joint_pos(h5_path: Path, t0: float, n: int) -> np.ndarray:
    f = h5py.File(h5_path, "r")
    x = np.asarray(f["robot_state/joint_positions"], dtype=np.float64)
    t = np.asarray(f["timestamps/joint_positions"], dtype=np.float64).ravel()
    f.close()
    o = np.argsort(t)
    grid = t0 + np.arange(n) / FS
    return np.stack([np.interp(grid, t[o], x[o, c]) for c in range(x.shape[1])]).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "test", "all"], default="all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true", help="overwrite even if joint_pos exists")
    a = p.parse_args()
    names = []
    for sp in (["train", "test"] if a.split == "all" else [a.split]):
        names += (ROOT / f"splits/{sp}_split1.txt").read_text().split()
    out_dir = ROOT / "npz"
    tmp = ROOT / "h5"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = []
    for n in names:
        path = out_dir / f"{n}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        if (not a.force) and "joint_pos" in z.files:
            continue
        todo.append(n)
    if a.limit:
        todo = todo[: a.limit]
    print(f"[backfill] {len(todo)} files", flush=True)
    rf = HTTPRangeFile(URL)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    for i, n in enumerate(todo):
        t = time.time()
        path = out_dir / f"{n}.npz"
        h5 = tmp / f"{n}.h5"
        try:
            z = dict(np.load(path))
            stream_member(rf, zf.getinfo(f"data/{n}.h5"), h5)
            jp = extract_joint_pos(h5, float(z["t0"]), int(z["force"].shape[1]))
            z["joint_pos"] = jp
            np.savez_compressed(path, **z)
            print(f"[{i + 1}/{len(todo)}] {n} +joint_pos {time.time() - t:.0f}s", flush=True)
        except Exception as e:
            print(f"[{i + 1}/{len(todo)}] {n} FAILED: {e!r}", flush=True)
        finally:
            h5.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
