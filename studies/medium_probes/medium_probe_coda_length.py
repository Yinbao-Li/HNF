#!/usr/bin/env python3
"""S0b (medium-probe study): measured band-limited coda length after S in cells #2 / #5
and same-station controls. Go/No-Go gate for H1/H2 on STEAD (docs/medium_probes/MEDIUM_PROBE_STUDY_DESIGN.md §8).

Coda length L = time after S onset until the smoothed 3-component RMS amplitude first drops
below k x pre-P noise RMS (k=2 by default), searched from S+1 s; capped by the record end
(censored flag kept). Bands 2-4, 4-8, 8-16 Hz (4-pole Butterworth, zero phase).

Arms follow the facies same-station design: "in" = path midpoint inside the 0.25 deg cell,
"ctrl" = same site, path midpoint outside the cell +/- half-cell buffer.
S/P onsets: STEAD catalogue samples (feasibility only; the main analysis uses the frozen picker).

  PYTHONPATH=. python studies/medium_probes/medium_probe_coda_length.py
"""
import argparse, json, os, sys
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
CELLS = {2: (-116.375, 33.375), 5: (-116.375, 33.875)}
BANDS = [(2, 4), (4, 8), (8, 16)]


def cell_xy(lon, lat):
    return np.floor(lon / GRID) * GRID + GRID / 2, np.floor(lat / GRID) * GRID + GRID / 2


def coda_lengths(w, p, s, k, smooth_s=1.0):
    """w (6000,3) -> per band: (L seconds, censored bool, noise_ok bool)."""
    out = []
    n0 = int(max(0, p - 0.5 * FS))
    win = int(smooth_s * FS)
    ker = np.ones(win) / win
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
        x = sosfiltfilt(sos, w.astype(np.float64) - w.mean(0), axis=0)
        e = np.sqrt(np.convolve((x ** 2).sum(1), ker, mode="same"))
        if n0 < 2 * win:
            out.append((np.nan, False, False)); continue
        noise = np.median(e[win // 2: n0 - win // 2])
        i0 = int(s + 1.0 * FS)
        tail = e[i0: len(e) - win // 2]
        below = np.nonzero(tail < k * noise)[0]
        if below.size:
            out.append(((i0 + below[0] - s) / FS, False, True))
        else:
            out.append(((len(e) - win // 2 - s) / FS, True, True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="outputs/structure_residual_socal/traces_with_structure.csv")
    ap.add_argument("--panel", default="outputs/shape_labels_expanded/socal/panel_selection.csv")
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--max-ctrl-per-site", type=int, default=60)
    ap.add_argument("--out-dir", default="results/medium_probe")
    a = ap.parse_args()

    df = pd.read_csv(a.traces)
    panel = pd.read_csv(a.panel, usecols=["trace_name", "chunk", "p_arrival_sample", "s_arrival_sample"])
    df = df.merge(panel, on="trace_name", how="inner")
    gx, gy = cell_xy(df.path_mid_lon.values, df.path_mid_lat.values)
    rows = []
    rng = np.random.default_rng(0)
    for rank, (lo, la) in CELLS.items():
        inm = np.isclose(gx, lo) & np.isclose(gy, la)
        near = (np.abs(gx - lo) <= GRID / 2 + 1e-9) & (np.abs(gy - la) <= GRID / 2 + 1e-9)
        for site in df.loc[inm, "site"].unique():
            sel_in = df[inm & (df.site == site)]
            ctrl = df[~near & (df.site == site)]
            if len(ctrl) > a.max_ctrl_per_site:
                ctrl = ctrl.iloc[rng.choice(len(ctrl), a.max_ctrl_per_site, replace=False)]
            for arm, sub in (("in", sel_in), ("ctrl", ctrl)):
                for r in sub.itertuples():
                    rows.append(dict(rank=rank, arm=arm, site=site, trace_name=r.trace_name, chunk=int(r.chunk),
                                     mag=r.mag, dist_km=r.dist_km, p=r.p_arrival_sample, s=r.s_arrival_sample))
    T = pd.DataFrame(rows)
    print(f"traces to read: {len(T)}  (in: {(T.arm=='in').sum()}, ctrl: {(T.arm=='ctrl').sum()})", flush=True)

    res = []
    for ch, sub in T.groupby("chunk"):
        with h5py.File(STEAD_DIR / f"chunk{ch}_eofextract" / f"chunk{ch}.hdf5", "r") as f:
            for r in sub.itertuples():
                try:
                    w = f["data"][r.trace_name][()]
                except KeyError:
                    continue
                for (blo, bhi), (L, cens, ok) in zip(BANDS, coda_lengths(w, r.p, r.s, a.k)):
                    res.append(dict(r._asdict(), band=f"{blo}-{bhi}", L=L, censored=cens, noise_ok=ok))
        print(f"  chunk {ch} done", flush=True)
    R = pd.DataFrame(res).drop(columns=["Index"])
    R = R[R.noise_ok]
    os.makedirs(a.out_dir, exist_ok=True)
    R.to_csv(f"{a.out_dir}/coda_length_traces.csv", index=False)

    summary = []
    for (rank, band), g in R.groupby(["rank", "band"]):
        row = dict(rank=rank, band=band)
        for arm in ("in", "ctrl"):
            ga = g[g.arm == arm]
            row[f"{arm}_n"] = len(ga)
            row[f"{arm}_L_med"] = float(ga.L.median())
            row[f"{arm}_censored_frac"] = float(ga.censored.mean())
        for thr in (20, 30):
            q = g[g.L >= thr]
            qi, qc = q[q.arm == "in"], q[q.arm == "ctrl"]
            both = set(qi.site) & set(qc.site)
            row[f"in_ge{thr}"] = len(qi)
            row[f"ctrl_ge{thr}"] = len(qc)
            row[f"sites_both_ge{thr}"] = len(both)
            row[f"in_ge{thr}_on_both_sites"] = int(qi.site.isin(both).sum())
            row[f"go_{thr}"] = bool(len(both) >= 8 and qi.site.isin(both).sum() >= 8 and qc.site.isin(both).sum() >= 8)
        summary.append(row)
    S = pd.DataFrame(summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(S.to_string(index=False))
    # magnitude dependence of in-cell coda length
    R["mbin"] = pd.cut(R.mag, [-1, 1.0, 1.5, 2.0, 2.5, 9])
    M = R.groupby(["rank", "band", "mbin"], observed=True).agg(n=("L", "size"), L_med=("L", "median"),
                                                               ge20=("L", lambda x: int((x >= 20).sum())))
    print(M.to_string())
    json.dump(dict(args=vars(a), summary=summary), open(f"{a.out_dir}/coda_length_summary.json", "w"), indent=1, default=lambda o: o.item())
    print("saved", f"{a.out_dir}/coda_length_summary.json")


if __name__ == "__main__":
    main()
