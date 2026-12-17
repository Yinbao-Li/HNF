#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-registered same-station province tests for Türkiye 2023 (discovery bar locked).

Definitions are fixed in docs/medium_probes/TURKEY2023_HARDENING_PROTOCOL.md and must not be
edited after inspecting β_res maps. Discovery bar: ≥8 stations, MW p<0.05,
≥8 traces per arm per station. Ceilings are not touched here.

Example
-------
  PYTHONPATH=. python studies/medium_probes/validate_turkey2023_preregistered_provinces.py \\
    --traces outputs/structure_residual_turkey2023/traces_with_structure.csv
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
BG = "#FFFEF9"

# LOCKED before TK densification maps are interpreted.
PROVINCES = {
    "eaf_corridor_15_30": {
        "description": "path midpoint ≤15 km of GEM fault vs ≥30 km (15–30 km excluded)",
        "near_km": 15.0,
        "far_km": 30.0,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", required=True)
    p.add_argument("--min-stations", type=int, default=8)
    p.add_argument("--min-per-arm", type=int, default=8)
    p.add_argument("--output-dir", default="")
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
    return float(z), float(erfc(abs(z) / sqrt(2.0)))


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def eval_corridor(df: pd.DataFrame, near_km: float, far_km: float, min_arm: int) -> dict:
    site_rows = []
    paired_in, paired_out = [], []
    for site, g in df.groupby("site"):
        near = g[g["fault_dist_km"] <= near_km]["beta_resid"].to_numpy(float)
        far = g[g["fault_dist_km"] >= far_km]["beta_resid"].to_numpy(float)
        if len(near) < min_arm or len(far) < min_arm:
            continue
        site_rows.append(
            {
                "site": site,
                "n_near": int(len(near)),
                "n_far": int(len(far)),
                "beta_near": float(np.nanmedian(near)),
                "beta_far": float(np.nanmedian(far)),
                "delta": float(np.nanmedian(near) - np.nanmedian(far)),
            }
        )
        paired_in.append(near)
        paired_out.append(far)
    sites = pd.DataFrame(site_rows)
    if sites.empty:
        return {
            "n_sites_paired": 0,
            "meets_discovery_threshold": False,
            "sites": [],
        }
    a = np.concatenate(paired_in)
    b = np.concatenate(paired_out)
    z, p = _mw_p(a, b)
    d = _cohen_d(a, b)
    sd = sites["delta"].to_numpy(float)
    return {
        "n_sites_paired": int(len(sites)),
        "delta_med_pooled": float(np.nanmedian(a) - np.nanmedian(b)),
        "site_delta_med": float(np.nanmedian(sd)),
        "site_delta_frac_neg": float((sd < 0).mean()),
        "cohen_d": d,
        "mw_z": z,
        "mw_p": p,
        "meets_discovery_threshold": bool(len(sites) >= 8 and p < 0.05),
        "sites": sites.to_dict(orient="records"),
    }


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.traces)
    out = Path(args.output_dir) if args.output_dir else Path(args.traces).resolve().parent
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "non_negotiables": {
            "min_stations": args.min_stations,
            "min_per_arm": args.min_per_arm,
            "ceilings": "frozen elsewhere; not modified here",
        },
        "provinces": {},
    }
    for key, spec in PROVINCES.items():
        res = eval_corridor(df, spec["near_km"], spec["far_km"], args.min_per_arm)
        res["description"] = spec["description"]
        # hard gate: even if caller changes CLI, discovery flag uses locked 8
        res["meets_discovery_threshold"] = bool(res["n_sites_paired"] >= 8 and res.get("mw_p", 1) < 0.05)
        report["provinces"][key] = {k: v for k, v in res.items() if k != "sites"}
        pd.DataFrame(res.get("sites") or []).to_csv(out / f"preregistered_{key}_by_site.csv", index=False)

        if res.get("sites"):
            sites = pd.DataFrame(res["sites"]).sort_values("delta")
            fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=BG)
            colors = ["#B91C1C" if v < 0 else "#1D4ED8" for v in sites["delta"]]
            ax.barh(sites["site"], sites["delta"], color=colors, height=0.7)
            ax.axvline(0, color="#78716C", lw=1)
            ax.set_xlabel(r"same-station $\Delta\beta$ (near−far)", color=C_INK)
            ax.set_title(
                f"{key}: {res['n_sites_paired']} stations; pass={res['meets_discovery_threshold']}",
                color=C_INK,
                fontsize=11,
            )
            fig.tight_layout()
            fig.savefig(out / f"preregistered_{key}.png", dpi=args.dpi, facecolor=BG)
            plt.close(fig)

    (out / "preregistered_provinces.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    any_pass = any(v.get("meets_discovery_threshold") for v in report["provinces"].values())
    if not any_pass:
        raise SystemExit(
            "NO province met the locked ≥8-station discovery bar. "
            "Do not claim Domain-I Anatolian closure; acquire denser TK/TADAS data."
        )


if __name__ == "__main__":
    main()
