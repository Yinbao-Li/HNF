#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stream REASSEMBLE recordings from the TU Wien zip, keep only force/torque/proprioception + segment labels.

Per recording → data/reassemble/npz/<name>.npz (signals resampled to 1 kHz on a common clock) and
<name>_segments.json (high-level actions with nested low-level skills, absolute start/end in s).
The multi-GB h5 (video, audio, events) is deleted after conversion.

  python studies/cross_domain/reassemble_fetch.py --split train --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from studies.medium_probes.remote_zip import HTTPRangeFile  # noqa: E402

URL = "https://researchdata.tuwien.ac.at/records/0ewrv-8cb44/files/data.zip?download=1"
ROOT = Path("data/reassemble")
SIGNALS = {  # key → (h5 dataset, timestamps key)
    "force": ("robot_state/measured_force", "measured_force"),
    "torque": ("robot_state/measured_torque", "measured_torque"),
    "joint_pos": ("robot_state/joint_positions", "joint_positions"),
    "joint_eff": ("robot_state/joint_efforts", "joint_efforts"),
    "joint_vel": ("robot_state/joint_velocities", "joint_velocities"),
    "grip_pos": ("robot_state/gripper_positions", "gripper_positions"),
    "grip_eff": ("robot_state/gripper_efforts", "gripper_efforts"),
}
FS = 1000.0


def text(x):
    v = x[()]
    return v.decode() if isinstance(v, bytes) else str(v)


def convert(h5_path: Path, out_dir: Path) -> dict:
    f = h5py.File(h5_path, "r")
    ts = f["timestamps"]
    t0 = max(float(np.asarray(ts[k])[0]) for _, k in SIGNALS.values())
    t1 = min(float(np.asarray(ts[k])[-1]) for _, k in SIGNALS.values())
    grid = t0 + np.arange(int((t1 - t0) * FS)) / FS
    out = {"t0": t0, "fs": FS}
    for name, (ds, tk) in SIGNALS.items():
        x, t = np.asarray(f[ds], dtype=np.float64), np.asarray(ts[tk], dtype=np.float64).ravel()
        o = np.argsort(t)
        out[name] = np.stack([np.interp(grid, t[o], x[o, c]) for c in range(x.shape[1])]).astype(np.float32)
    segs = []
    for k in sorted(f["segments_info"], key=int):
        s = f["segments_info"][k]
        hi = {"text": text(s["text"]), "start": float(s["start"][()]), "end": float(s["end"][()]),
              "success": bool(s["success"][()]), "low": []}
        if "low_level" in s:
            for kk in sorted(s["low_level"], key=int):
                ll = s["low_level"][kk]
                hi["low"].append({"text": text(ll["text"]), "start": float(ll["start"][()]),
                                  "end": float(ll["end"][()]), "success": bool(ll["success"][()])})
        segs.append(hi)
    f.close()
    name = h5_path.stem
    np.savez_compressed(out_dir / f"{name}.npz", **out)
    (out_dir / f"{name}_segments.json").write_text(json.dumps(segs))
    return {"name": name, "dur_s": len(grid) / FS, "n_high": len(segs), "n_low": sum(len(s["low"]) for s in segs)}


def stream_member(rf: HTTPRangeFile, zi, dst: Path):
    """One sequential range GET per member, inflated on the fly (per-block requests are latency-bound)."""
    import struct
    import urllib.request
    import zlib

    rf.seek(zi.header_offset)
    hdr = rf.read(30)
    n, m = struct.unpack("<HH", hdr[26:30])
    a = zi.header_offset + 30 + n + m
    req = urllib.request.Request(rf.url, headers={"Range": f"bytes={a}-{a + zi.compress_size - 1}"})
    dec = zlib.decompressobj(-15) if zi.compress_type == 8 else None
    with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as fo:
        while True:
            buf = r.read(4 << 20)
            if not buf:
                break
            fo.write(dec.decompress(buf) if dec else buf)
        if dec:
            fo.write(dec.flush())
    if dst.stat().st_size != zi.file_size:
        raise IOError(f"size mismatch {dst.stat().st_size} != {zi.file_size}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "test", "all"], default="train")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out_dir = ROOT / "npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "h5"
    tmp.mkdir(parents=True, exist_ok=True)
    names = []
    for sp in (["train", "test"] if a.split == "all" else [a.split]):
        names += (ROOT / f"splits/{sp}_split1.txt").read_text().split()
    names = [n for n in names if not (out_dir / f"{n}.npz").exists()]
    if a.limit:
        names = names[:a.limit]
    import io
    import zipfile

    rf = HTTPRangeFile(URL)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    for i, n in enumerate(names):
        t = time.time()
        h5 = tmp / f"{n}.h5"
        try:
            stream_member(rf, zf.getinfo(f"data/{n}.h5"), h5)
            info = convert(h5, out_dir)
            print(f"[{i + 1}/{len(names)}] {info} {h5.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f}s",
                  flush=True)
        except Exception as e:  # keep going; a failed file can be retried later
            print(f"[{i + 1}/{len(names)}] {n} FAILED: {e!r}", flush=True)
        finally:
            h5.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
