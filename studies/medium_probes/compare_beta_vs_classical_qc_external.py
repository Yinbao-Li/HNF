#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Classical single-trace q_c vs β_res for an external (non-STEAD) HDF5 panel.

Example
-------
  PYTHONPATH=. python studies/medium_probes/compare_beta_vs_classical_qc_external.py \\
    --traces outputs/structure_residual_turkey2023/traces_with_structure.csv \\
    --waveforms data/turkey2023_ko/waveforms.hdf5 \\
    --top outputs/structure_residual_turkey2023/top_anomalies.csv \\
    --output-dir outputs/structure_residual_turkey2023
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from studies.medium_probes.compare_beta_vs_classical_qc import classical_qc_slope

C_INK = "#1C1917"
C_MUTED = "#78716C"
BG = "#FFFEF9"
GRID = 0.25


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", required=True)
    p.add_argument("--waveforms", required=True)
    p.add_argument("--top", required=True)
    p.add_argument("--max-traces", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dpi", type=int, default=180)
    return p.parse_args()


def _cell_key(lon: float, lat: float, grid: float = GRID):
    gx = np.floor(lon / grid) * grid + 0.5 * grid
    gy = np.floor(lat / grid) * grid + 0.5 * grid
    return round(float(gx), 6), round(float(gy), 6)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.traces)
    top = pd.read_csv(args.top).head(8)
    rng = np.random.default_rng(args.seed)
    if len(df) > args.max_traces:
        df = df.iloc[rng.choice(len(df), size=args.max_traces, replace=False)].copy()

    qc = np.full(len(df), np.nan)
    with h5py.File(args.waveforms, "r") as h5:
        data = h5["data"]
        for i, name in enumerate(df["trace_name"].astype(str)):
            if name not in data:
                continue
            wave = np.asarray(data[name][()], dtype=np.float64)
            try:
                qc[i] = classical_qc_slope(wave)
            except Exception:
                qc[i] = np.nan
    df["qc_slope"] = qc
    ok = df["qc_slope"].notna() & df["beta_resid"].notna()
    sub = df.loc[ok].copy()
    r = float(np.corrcoef(sub["beta_resid"], sub["qc_slope"])[0, 1]) if len(sub) > 5 else float("nan")

    # residualize beta on qc
    A = np.column_stack([sub["qc_slope"].to_numpy(float), np.ones(len(sub))])
    coef, *_ = np.linalg.lstsq(A, sub["beta_resid"].to_numpy(float), rcond=None)
    sub["beta_resid_qc"] = sub["beta_resid"].to_numpy(float) - A @ coef

    cell_rows = []
    for rec in top.itertuples(index=False):
        clon, clat = float(rec.lon), float(rec.lat)
        keys = [_cell_key(lo, la) for lo, la in zip(sub["path_mid_lon"], sub["path_mid_lat"])]
        sub["_k"] = keys
        in_m = sub["_k"].apply(lambda k: abs(k[0] - clon) < 1e-6 and abs(k[1] - clat) < 1e-6)
        inside = sub[in_m]
        outside = sub[~in_m]
        cell_rows.append(
            {
                "rank": int(rec.rank),
                "lon": clon,
                "lat": clat,
                "n_in": int(len(inside)),
                "delta_beta": float(inside["beta_resid"].median() - outside["beta_resid"].median())
                if len(inside) and len(outside)
                else float("nan"),
                "delta_beta_qc": float(inside["beta_resid_qc"].median() - outside["beta_resid_qc"].median())
                if len(inside) and len(outside)
                else float("nan"),
            }
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / "beta_vs_classical_qc.csv", index=False)
    cells = pd.DataFrame(cell_rows)
    cells.to_csv(out / "beta_vs_classical_qc_cells.csv", index=False)
    summary = {
        "n": int(len(sub)),
        "r_beta_qc": r,
        "note": "Independence vs classical q_c only; no regional V_S/Q cube available for Türkiye in this study.",
        "cells": cells.to_dict(orient="records"),
    }
    (out / "beta_vs_classical_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor=BG)
    ax.scatter(sub["qc_slope"], sub["beta_resid"], s=6, alpha=0.25, c="#44403C", linewidths=0)
    ax.set_xlabel(r"classical $q_c$ slope", color=C_INK)
    ax.set_ylabel(r"$\beta_{\mathrm{res}}$", color=C_INK)
    ax.set_title(rf"Türkiye 2023: $r$={r:.2f} (n={len(sub)})", color=C_INK, fontsize=11)
    ax.grid(True, color="#E7E5E4", lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#D6D3D1")
    fig.tight_layout()
    fig.savefig(out / "beta_vs_classical_qc.png", dpi=args.dpi, facecolor=BG)
    fig.savefig(out / "beta_vs_classical_qc.pdf", facecolor=BG)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
