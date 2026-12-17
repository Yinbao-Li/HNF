#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Station-controlled fault-proximity contrast for Türkiye 2023 panel.

Because KO station density is too low for ≥8-site 0.25° cells, this script
tests a coarser, pre-registerable hypothesis that still respects same-station
design: within each station, do paths whose midpoints are nearer mapped active
faults show different β_res than that station's farther paths?

Example
-------
  PYTHONPATH=. python studies/medium_probes/validate_turkey2023_fault_proximity.py
"""

from __future__ import annotations

import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C_INK = "#1C1917"
C_MUTED = "#78716C"
BG = "#FFFEF9"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", default="outputs/structure_residual_turkey2023/traces_with_structure.csv")
    p.add_argument("--near-km", type=float, default=10.0)
    p.add_argument("--far-km", type=float, default=25.0)
    p.add_argument("--min-pair-n", type=int, default=8)
    p.add_argument("--min-per-arm", type=int, default=8)
    p.add_argument("--output-dir", default="outputs/structure_residual_turkey2023")
    p.add_argument("--dpi", type=int, default=180)
    return p.parse_args()


def _mw_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    ranks = pd.Series(allv).rank().to_numpy()
    ra = ranks[: len(a)].sum()
    na, nb = len(a), len(b)
    u = ra - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sig = np.sqrt(na * nb * (na + nb + 1) / 12.0)
    z = (u - mu) / max(sig, 1e-9)
    p = float(erfc(abs(z) / sqrt(2.0)))
    return float(z), p


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.traces)
    site_rows = []
    paired_near, paired_far = [], []
    for site, g in df.groupby("site"):
        near = g[g["fault_dist_km"] <= args.near_km]["beta_resid"].to_numpy(float)
        far = g[g["fault_dist_km"] >= args.far_km]["beta_resid"].to_numpy(float)
        if len(near) < args.min_per_arm or len(far) < args.min_per_arm:
            continue
        delta = float(np.nanmedian(near) - np.nanmedian(far))
        site_rows.append(
            {
                "site": site,
                "n_near": int(len(near)),
                "n_far": int(len(far)),
                "beta_near": float(np.nanmedian(near)),
                "beta_far": float(np.nanmedian(far)),
                "delta": delta,
            }
        )
        paired_near.append(near)
        paired_far.append(far)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.DataFrame(site_rows)
    sites.to_csv(out / "fault_proximity_by_site.csv", index=False)

    if paired_near:
        a = np.concatenate(paired_near)
        b = np.concatenate(paired_far)
        z, p = _mw_p(a, b)
        d = _cohen_d(a, b)
        site_delta = sites["delta"].to_numpy(float)
        summary = {
            "n_sites_paired": int(len(sites)),
            "near_km": args.near_km,
            "far_km": args.far_km,
            "delta_med_pooled": float(np.nanmedian(a) - np.nanmedian(b)),
            "site_delta_med": float(np.nanmedian(site_delta)),
            "site_delta_frac_neg": float((site_delta < 0).mean()),
            "cohen_d": d,
            "mw_z": z,
            "mw_p": p,
            "meets_discovery_threshold": bool(len(sites) >= args.min_pair_n and p < 0.05),
            "interpretation": (
                "near-fault midpoints vs far midpoints at the same stations; "
                "negative site_delta => faster coda decay nearer mapped faults"
            ),
        }
    else:
        summary = {"n_sites_paired": 0, "meets_discovery_threshold": False}

    (out / "fault_proximity_same_station.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if len(sites):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=BG)
        order = sites.sort_values("delta")
        colors = ["#B91C1C" if v < 0 else "#1D4ED8" for v in order["delta"]]
        ax.barh(order["site"], order["delta"], color=colors, height=0.7)
        ax.axvline(0, color=C_MUTED, lw=1)
        ax.set_xlabel(r"same-station $\Delta\beta$ (near−far fault)", color=C_INK)
        ax.set_title(
            f"Türkiye 2023 fault-proximity contrast ({len(sites)} stations)",
            color=C_INK,
            fontsize=11,
        )
        ax.grid(True, axis="x", color="#E7E5E4", lw=0.6)
        fig.tight_layout()
        fig.savefig(out / "fault_proximity_same_station.png", dpi=args.dpi, facecolor=BG)
        fig.savefig(out / "fault_proximity_same_station.pdf", facecolor=BG)
        plt.close(fig)

    md = [
        "# Türkiye 2023 fault-proximity same-station test",
        "",
        f"- Near arm: fault_dist ≤ {args.near_km} km; far arm: ≥ {args.far_km} km.",
        f"- Paired stations: **{summary.get('n_sites_paired', 0)}**",
        f"- Site-median Δβ (near−far): **{summary.get('site_delta_med', float('nan'))}**",
        f"- Sign agreement (Δβ<0): **{summary.get('site_delta_frac_neg', float('nan'))}**",
        f"- Cohen d / MW p: **{summary.get('cohen_d', float('nan'))}** / **{summary.get('mw_p', float('nan'))}**",
        f"- Meets ≥{args.min_pair_n} stations & p<0.05: **{summary.get('meets_discovery_threshold')}**",
        "",
        "This is a coarser same-station design than 0.25° cells; it does not claim SoCal Salton geography.",
    ]
    (out / "FAULT_PROXIMITY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
