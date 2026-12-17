#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Path-state monitoring scaffold (application #4) — residual time series only.

Uses expanded SoCal shape labels (no new waveform pass). For each fixed station
with enough years, builds yearly medians of:
  - coda_path_residual
  - multipath fraction
  - impulsive_fastQ fraction

Pre-registered checks
---------------------
S1 Seasonal: correlate station-year series month-of-year amplitude via
   within-year month medians (if timestamps dense) OR year-median vs nothing —
   primary: month cycle on pooled traces (Spearman |month-6.5| vs residual).
S2 Stability: year-to-year std of station medians; report fraction of stations
   with |trend| large.
S3 Honesty: this is NOT tomography; classical catalog-coda incremental test is
   deferred (needs parallel classical series). Null seasonal association is a
   valid scientific outcome.

Example
-------
  PYTHONPATH=. python studies/propagation_dynamics/run_path_state_monitoring.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="outputs/shape_labels_expanded/socal/traces_labeled.csv",
    )
    p.add_argument("--output-dir", default="outputs/path_state_monitoring")
    p.add_argument("--min-station-traces", type=int, default=40)
    p.add_argument("--min-years", type=int, default=4)
    p.add_argument("--season-success-rho", type=float, default=0.15)
    return p.parse_args()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x)
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(len(x), dtype=float)
        return r

    if a.size < 5 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    df["t"] = pd.to_datetime(df["t"], utc=True, errors="coerce")
    df = df.dropna(subset=["t", "station", "coda_path_residual", "shape"])
    if "fixed_station" in df.columns:
        df = df[df["fixed_station"].astype(float) > 0.5].copy()
    df["month"] = df["t"].dt.month
    df["year"] = df["t"].dt.year
    df["is_multipath"] = (df["shape"] == "multipath").astype(float)
    df["is_impulsive"] = (df["shape"] == "impulsive_fastQ").astype(float)
    print(f"[path-state] n={len(df)} stations={df['station'].nunique()}", flush=True)

    # S1: pooled seasonal (month) association
    month_med = (
        df.groupby("month")
        .agg(
            n=("coda_path_residual", "size"),
            coda_med=("coda_path_residual", "median"),
            mp_frac=("is_multipath", "mean"),
            imp_frac=("is_impulsive", "mean"),
        )
        .reset_index()
    )
    # distance from mid-year as crude hydro season proxy
    season_x = np.abs(month_med["month"].to_numpy(float) - 6.5)
    s1 = {
        "rho_coda_vs_abs_month_mid": spearman(season_x, month_med["coda_med"].to_numpy(float)),
        "rho_mp_vs_abs_month_mid": spearman(season_x, month_med["mp_frac"].to_numpy(float)),
        "rho_coda_vs_month": spearman(month_med["month"].to_numpy(float), month_med["coda_med"].to_numpy(float)),
        "month_table": month_med.to_dict(orient="records"),
    }
    s1["seasonal_hit"] = bool(
        np.isfinite(s1["rho_coda_vs_abs_month_mid"])
        and abs(s1["rho_coda_vs_abs_month_mid"]) >= args.season_success_rho
    )

    # Per-station year series
    st_rows = []
    for st, sub in df.groupby("station"):
        if len(sub) < args.min_station_traces:
            continue
        years = sorted(sub["year"].unique())
        if len(years) < args.min_years:
            continue
        ymed = sub.groupby("year")["coda_path_residual"].median()
        # linear trend vs year
        y = ymed.index.to_numpy(float)
        v = ymed.to_numpy(float)
        if len(y) >= 3 and np.std(y) > 0:
            coef = np.polyfit(y, v, 1)[0]
        else:
            coef = float("nan")
        st_rows.append(
            {
                "station": st,
                "n": int(len(sub)),
                "n_years": int(len(years)),
                "coda_year_std": float(np.std(v)),
                "coda_year_trend_per_year": float(coef) if np.isfinite(coef) else float("nan"),
                "mp_frac": float(sub["is_multipath"].mean()),
            }
        )
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(out / "station_year_stats.csv", index=False)
    month_med.to_csv(out / "month_medians.csv", index=False)

    s2 = {
        "n_stations": int(len(st_df)),
        "median_year_std": float(st_df["coda_year_std"].median()) if len(st_df) else float("nan"),
        "frac_abs_trend_gt_0.005": float((st_df["coda_year_trend_per_year"].abs() > 0.005).mean())
        if len(st_df)
        else float("nan"),
    }

    verdict = (
        "SEASONAL SIGNAL: month cycle correlates with coda residual "
        f"(|ρ|={abs(s1['rho_coda_vs_abs_month_mid']):.2f}) — still not tomography; needs classical control"
        if s1["seasonal_hit"]
        else "NULL seasonal association on SoCal panel (valid outcome). "
        "Path-state layer is a monitoring scaffold, not a discovery claim."
    )

    summary = {
        "n_traces": int(len(df)),
        "input": args.input,
        "preregistered": {
            "S1_season_success": f"|rho_coda_vs_abs_month_mid| >= {args.season_success_rho}",
            "scope": "residual / facies time series only; NOT velocity tomography",
            "deferred": "incremental value vs catalog-timed classical coda time series",
        },
        "S1_seasonal": s1,
        "S2_station_stability": s2,
        "verdict": verdict,
    }
    # strip huge month_table duplication in S1 for json cleanliness — keep file
    s1_json = {k: v for k, v in s1.items() if k != "month_table"}
    summary["S1_seasonal"] = s1_json
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Path-state monitoring scaffold",
        "",
        f"Input: `{args.input}` (n={len(df)})",
        "",
        f"**Verdict:** {verdict}",
        "",
        "## S1 Seasonal (pooled month medians)",
        f"- ρ(coda_med, |month−6.5|): {s1['rho_coda_vs_abs_month_mid']:.3f}",
        f"- ρ(multipath_frac, |month−6.5|): {s1['rho_mp_vs_abs_month_mid']:.3f}",
        f"- seasonal_hit? **{s1['seasonal_hit']}**",
        "",
        "## S2 Station-year stability",
        f"- stations used: {s2['n_stations']}",
        f"- median year-std(coda residual): {s2['median_year_std']:.4f}",
        f"- frac |trend|>0.005 /yr: {s2['frac_abs_trend_gt_0.005']:.3f}",
        "",
        "## Reading",
        "- Not tomography; not crustal health.",
        "- Next: build parallel classical catalog-coda series for Δ-incremental test.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "PREREGISTER.md").write_text(
        "\n".join(
            [
                "# Pre-registration (path-state)",
                "",
                "1. Primary endpoint: seasonal |ρ| of month-median coda_path_residual vs |month-6.5|.",
                f"2. Success bar: |ρ| ≥ {args.season_success_rho}.",
                "3. Failure = NULL (publishable as absence of seasonal path-state on this panel).",
                "4. Out of scope: Vp/Vs inversion, healing index, earthquake prediction.",
                "5. Follow-up required before any PNF-unique claim: classical coda control series.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("\n".join(lines))
    print(f"[path-state] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
