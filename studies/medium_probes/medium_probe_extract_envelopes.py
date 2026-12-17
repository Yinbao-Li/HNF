#!/usr/bin/env python3
"""Medium probe S1: extract band-limited energy envelopes around S for the SoCal box.

Blind to the pre-registered hypothesis cells: traces whose path midpoint falls inside the
#2 / #5 0.25-deg cells or their half-cell buffer are excluded here (they are only opened in S4).

Per trace and band (2-4, 4-8, 8-16 Hz; 4-pole Butterworth, zero phase): mean 3-component
energy in 0.5 s bins from S-10 s to S+40 s (NaN past the record end) and the pre-P noise
energy level (median of 1 s smoothed energy from record start to P-0.5 s).
S/P onsets: STEAD catalogue samples (S4 must use the frozen picker).

  PYTHONPATH=. python studies/medium_probes/medium_probe_extract_envelopes.py
"""
import argparse, glob, os, sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
from hnf.stead_picking_dataset import STEAD_DIR  # noqa: E402

FS = 100.0
GRID = 0.25
HYP_CELLS = [(-116.375, 33.375), (-116.375, 33.875)]  # #2, #5 (blind until S4)
BANDS = [(2, 4), (4, 8), (8, 16)]
T0, T1, DT = -10.0, 40.0, 0.5
NB = int(round((T1 - T0) / DT))
SOS = [butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]
COLS = ["trace_name", "network_code", "receiver_code", "receiver_latitude", "receiver_longitude",
        "source_latitude", "source_longitude", "source_depth_km", "source_magnitude",
        "source_distance_km", "p_arrival_sample", "s_arrival_sample", "source_id", "trace_category", "snr_db"]


def select(mmin):
    rows = []
    for ch in range(1, 7):
        f = STEAD_DIR / f"chunk{ch}_eofextract" / f"chunk{ch}.csv"
        d = pd.read_csv(f, usecols=COLS, low_memory=False)
        d["chunk"] = ch
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    m = (D.trace_category == "earthquake_local") & D.source_magnitude.ge(mmin) & D.source_distance_km.between(20, 120)
    for c in ("source", "receiver"):
        m &= D[f"{c}_latitude"].between(32, 36) & D[f"{c}_longitude"].between(-121, -114)
    D = D[m & D.s_arrival_sample.notna() & D.p_arrival_sample.notna()].copy()
    D["mid_lon"] = (D.source_longitude + D.receiver_longitude) / 2
    D["mid_lat"] = (D.source_latitude + D.receiver_latitude) / 2
    gx = np.floor(D.mid_lon / GRID) * GRID + GRID / 2
    gy = np.floor(D.mid_lat / GRID) * GRID + GRID / 2
    blind = np.zeros(len(D), bool)
    for lo, la in HYP_CELLS:
        blind |= (np.abs(gx - lo) <= GRID / 2 + 1e-9) & (np.abs(gy - la) <= GRID / 2 + 1e-9)
    print(f"selected {len(D)}; blinded (hypothesis cells + buffer) {blind.sum()}", flush=True)
    return D[~blind].reset_index(drop=True)


def work(args):
    ch, names, ps, ss = args
    env = np.full((len(names), len(BANDS), NB), np.nan, np.float32)
    noise = np.full((len(names), len(BANDS)), np.nan, np.float32)
    ker = np.ones(int(FS)) / FS
    with h5py.File(STEAD_DIR / f"chunk{ch}_eofextract" / f"chunk{ch}.hdf5", "r") as f:
        for i, (n, p, s) in enumerate(zip(names, ps, ss)):
            try:
                w = f["data"][n][()].astype(np.float64)
            except KeyError:
                continue
            w -= w.mean(0)
            n0 = int(p - 0.5 * FS)
            for j, sos in enumerate(SOS):
                e = (sosfiltfilt(sos, w, axis=0) ** 2).sum(1)
                if n0 >= 2 * FS:
                    es = np.convolve(e, ker, mode="same")
                    noise[i, j] = np.median(es[int(FS / 2): n0 - int(FS / 2)])
                for k in range(NB):
                    a = int(round(s + (T0 + k * DT) * FS)); b = a + int(DT * FS)
                    if a >= 0 and b <= len(e):
                        env[i, j, k] = e[a:b].mean()
    return ch, env, noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmin", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/medium_probe/s1_envelopes.npz")
    a = ap.parse_args()
    D = select(a.mmin)
    jobs = []
    for ch, g in D.groupby("chunk"):
        idx = g.index.values
        for part in np.array_split(idx, max(1, len(idx) // 2000)):
            jobs.append((ch, D.trace_name.values[part], D.p_arrival_sample.values[part], D.s_arrival_sample.values[part], part))
    env = np.full((len(D), len(BANDS), NB), np.nan, np.float32)
    noise = np.full((len(D), len(BANDS)), np.nan, np.float32)
    with Pool(a.workers) as pool:
        for done, (r, part) in enumerate(zip(pool.imap(work, [j[:4] for j in jobs]), [j[4] for j in jobs])):
            env[part], noise[part] = r[1], r[2]
            print(f"  job {done + 1}/{len(jobs)} (chunk {r[0]})", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    D.to_csv(a.out.replace(".npz", "_meta.csv"), index=False)
    np.savez_compressed(a.out, env=env, noise=noise, t0=T0, dt=DT, bands=np.array(BANDS))
    print("saved", a.out, env.shape)


if __name__ == "__main__":
    main()
