# -*- coding: utf-8 -*-
"""Map SST RDG (b1<0, b2>0) to ocean length-scale physics + independent checks.

Hypothesis H_phys:
  Under graph_diffusion (ℓ=0.5), g(r)=softplus(b0+b1 r̂+b2 r̂²) with b1<0, b2>0 means:
    - near-field boost vs pure diffusion (local mesoscale coherence)
    - mid-range suppression (over-diffusive mixing across fronts / gradients)
    - mild far recovery (shared large-scale modes; not true wave lag)

Independent checks (no α refit):
  1) g(r) in physical km; mark Rossby / mesoscale bands
  2) Edge-wise |ΔSST| vs distance — fronts should sit where g is suppressed

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_sst_rdg_physics_map.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset
from hnf.sst_dataset import OUT_H, OUT_W, SST_SENSOR_POS, build_sensor_coords


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mine-json",
        type=str,
        default="outputs/propagation_dynamics/sst_alpha_rdg_closure_v3/hypothesis_mine.json",
    )
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-windows", type=int, default=48)
    p.add_argument("--seq-len", type=int, default=52)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/sst_rdg_physics_v1",
    )
    return p.parse_args()


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def sensor_latlon() -> tuple[np.ndarray, np.ndarray]:
    pos = SST_SENSOR_POS.astype(np.float64)
    lat = 90.0 - pos[:, 0] * (180.0 / max(OUT_H - 1, 1))
    lon = pos[:, 1] * (360.0 / max(OUT_W - 1, 1))
    return lat, lon


def haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    rlat = np.radians(lat)
    rlon = np.radians(lon)
    dlat = rlat[:, None] - rlat[None, :]
    dlon = rlon[:, None] - rlon[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(rlat)[:, None] * np.cos(rlat)[None, :] * np.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def g_of_rhat(rhat: np.ndarray, b0: float, b1: float, b2: float) -> np.ndarray:
    return softplus(b0 + b1 * rhat + b2 * rhat * rhat)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mined = json.loads(Path(args.mine_json).read_text())
    b0, b1, b2 = float(mined["b0"]), float(mined["b1"]), float(mined["b2"])

    coords = build_sensor_coords().numpy()
    dist_emb = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    lat, lon = sensor_latlon()
    dist_km = haversine_km(lat, lon)
    eye = np.eye(dist_emb.shape[0], dtype=bool)
    emb_off = dist_emb[~eye]
    km_off = dist_km[~eye]
    rhat_off = emb_off / max(float(emb_off.mean()), 1e-6)
    g_off = g_of_rhat(rhat_off, b0, b1, b2)

    r_grid = np.linspace(0.0, float(np.quantile(rhat_off, 0.99)), 200)
    g_grid = g_of_rhat(r_grid, b0, b1, b2)
    slope = float(np.polyfit(rhat_off, km_off, 1)[0])
    km_grid = slope * r_grid
    i_min = int(np.argmin(g_grid))
    r_star = float(r_grid[i_min])
    km_star = float(km_grid[i_min])
    g_star = float(g_grid[i_min])
    g0 = float(g_grid[0])

    ds = SSTSensorWindowDataset(
        split=args.split,
        seq_len=args.seq_len,
        max_windows=args.max_windows,
        seed=args.seed,
    )
    n = dist_emb.shape[0]
    sum_abs = np.zeros((n, n), dtype=np.float64)
    for i in range(len(ds)):
        x = ds[i]["x"].numpy()
        mu = x.mean(axis=1)
        sum_abs += np.abs(mu[:, None] - mu[None, :])
    mean_abs = sum_abs / max(len(ds), 1)
    abs_off = mean_abs[~eye]

    bins = np.quantile(km_off, np.linspace(0, 1, 9))
    bin_c, g_bin, abs_bin = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (km_off >= lo) & (km_off < hi if hi < bins[-1] else km_off <= hi)
        if int(m.sum()) < 10:
            continue
        bin_c.append(0.5 * (lo + hi))
        g_bin.append(float(g_off[m].mean()))
        abs_bin.append(float(abs_off[m].mean()))
    bin_c = np.asarray(bin_c)
    g_bin = np.asarray(g_bin)
    abs_bin = np.asarray(abs_bin)

    order = np.argsort(km_off)
    n_off = len(order)
    near = order[: n_off // 3]
    mid = order[n_off // 3 : 2 * n_off // 3]
    far = order[2 * n_off // 3 :]
    check = {
        "g_near": float(g_off[near].mean()),
        "g_mid": float(g_off[mid].mean()),
        "g_far": float(g_off[far].mean()),
        "abs_dSST_near": float(abs_off[near].mean()),
        "abs_dSST_mid": float(abs_off[mid].mean()),
        "abs_dSST_far": float(abs_off[far].mean()),
        "mid_has_higher_contrast_than_near": bool(abs_off[mid].mean() > abs_off[near].mean()),
        "mid_has_lower_g_than_near": bool(g_off[mid].mean() < g_off[near].mean()),
        "corr_g_vs_abs": float(np.corrcoef(g_off, abs_off)[0, 1]),
    }
    phys_pass = bool(check["mid_has_lower_g_than_near"] and check["mid_has_higher_contrast_than_near"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ax.plot(km_grid, g_grid, color="#0b6e4f", lw=2.2, label=r"$g(r)$")
    ax.axvline(km_star, color="#c44536", ls="--", lw=1.2, label=f"mid suppress ≈ {km_star:.0f} km")
    ax.axvspan(30, 150, color="#f4a261", alpha=0.15, label="mesoscale / Rd (schematic)")
    ax.axvspan(500, 2500, color="#457b9d", alpha=0.12, label="basin / shared-mode")
    ax.set_xlabel("Pairwise distance (km)")
    ax.set_ylabel("RDG gain g(r)")
    ax.set_title(f"SST RDG (b1={b1:.2f}<0, b2={b2:.2f}>0)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(bin_c, abs_bin, "o-", color="#1d3557", label=r"mean $|\Delta SST|$")
    ax2 = ax.twinx()
    ax2.plot(bin_c, g_bin, "s--", color="#0b6e4f", label="mean g(r)")
    ax.set_xlabel("Distance bin (km)")
    ax.set_ylabel(r"$|\Delta SST|$")
    ax2.set_ylabel("g(r)")
    ax.set_title("Independent check: contrast vs RDG")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig_path = out / "fig_sst_rdg_physics.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    # copy into paper figures dir if present
    paper_fig = ROOT / "docs" / "figures" / "propagation_dynamics"
    if paper_fig.is_dir():
        import shutil

        shutil.copy2(fig_path, paper_fig / "fig6_sst_rdg_physics.png")

    interpretation = {
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "sign_reading": {
            "b1_neg": "Gain falls with distance → near boost / mid cut vs e^{-r/ℓ}",
            "b2_pos": "Quadratic far recovery → shared-mode uplift, not wave lag",
        },
        "mechanism_map": {
            "near_boost": "Local mesoscale coherence (eddy / mixed-layer neighbors)",
            "mid_suppress_km": km_star,
            "mid_suppress": "Diffusion prior over-connects across frontal barriers",
            "far_recovery": "Basin/seasonal covariability",
        },
        "g0": g0,
        "g_min": g_star,
        "rhat_at_g_min": r_star,
        "km_at_g_min": km_star,
        "km_per_rhat_slope": slope,
        "check": check,
        "physics_consistency_pass": phys_pass,
        "claim_language": (
            "If phys_pass: RDG encodes near mesoscale coherence and mid-range frontal "
            "suppression relative to graph-diffusion; far uplift is shared-mode. "
            "Do not claim a new ocean law beyond this geometric consistency test."
        ),
    }
    (out / "physics_map.json").write_text(json.dumps(interpretation, indent=2))

    md = [
        "# SST RDG → ocean mechanism map",
        "",
        f"Mined: b0={b0:.3f}, **b1={b1:.3f}<0**, **b2={b2:.3f}>0** (ℓ=0.5 graph_diffusion).",
        "",
        "## Symbol → process",
        "",
        "| coeff | sign | process |",
        "|--|--|--|",
        "| b1 | <0 | Near **boost** / mid **cut** vs diffusion (mesoscale coherence; less cross-front mixing) |",
        "| b2 | >0 | Far **recovery** — basin/seasonal covariance, not finite-lag waves |",
        "",
        f"- g(r) minimum near **{km_star:.0f} km** (schematic mesoscale/Rd 30–150 km).",
        f"- g(0)={g0:.3f}, g_min={g_star:.3f}.",
        "",
        "## Independent check",
        "",
        f"- g_near={check['g_near']:.3f}, g_mid={check['g_mid']:.3f}, g_far={check['g_far']:.3f}",
        f"- |ΔSST| near/mid/far = {check['abs_dSST_near']:.4f} / {check['abs_dSST_mid']:.4f} / {check['abs_dSST_far']:.4f}",
        f"- mid lower g than near: **{check['mid_has_lower_g_than_near']}**",
        f"- mid higher contrast than near: **{check['mid_has_higher_contrast_than_near']}**",
        f"- corr(g, |ΔSST|) ≈ {check['corr_g_vs_abs']:.3f}",
        "",
        f"- **physics_consistency_pass**: **{'YES' if phys_pass else 'NO'}**",
        "",
        f"Figure: `{fig_path.name}`",
        "",
        interpretation["claim_language"],
        "",
    ]
    (out / "AGGREGATE.md").write_text("\n".join(md))
    print((out / "AGGREGATE.md").read_text())
    print(f"[sst-phys] done → {out}", flush=True)


if __name__ == "__main__":
    main()
