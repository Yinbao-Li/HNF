# -*- coding: utf-8 -*-
"""Sweep continuous mechanism paths (regime continuum).

Paths:
  wave → instantaneous   (delay 1→0; spatial fixed)
  wave → graph_diffusion (delay+spatial+normalize)
  instantaneous → graph_diffusion
  instantaneous → diffusion

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_unified_regime_continuum.py \\
    --output-dir outputs/propagation_dynamics/unified_continuum_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.propagation_dynamics.unified.continuum import (
    continuity_report,
    kernel_path_metrics,
    path_thetas,
    probe_mse_along_path,
)
from hnf.propagation_dynamics.unified.mechanism_coords import named_theta

PATHS = [
    ("wave", "instantaneous"),
    ("wave", "graph_diffusion"),
    ("instantaneous", "graph_diffusion"),
    ("instantaneous", "diffusion"),
    ("graph_diffusion", "diffusion"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--t", type=int, default=40)
    p.add_argument("--n-steps", type=int, default=11)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/unified_continuum_v1",
    )
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    g = torch.Generator().manual_seed(args.seed)
    xy = torch.rand(args.n, 2, generator=g) * 2 - 1
    dist = torch.cdist(xy, xy).to(device)
    dt = torch.tensor(1.0, device=device)
    # synthetic smooth field
    t = torch.arange(args.t, dtype=torch.float32)
    x = torch.sin(0.3 * t)[None, :] * torch.randn(args.n, 1, generator=g)
    x = x + 0.1 * torch.randn(args.n, args.t, generator=g)
    x = x.to(device)

    path_reports = []
    for a, b in PATHS:
        thetas = path_thetas(a, b, n=args.n_steps)
        # soft-blend normalize along path to avoid discrete snap: use start until end
        # (interpolate_theta already snaps at 0.5; record it)
        krows = kernel_path_metrics(dist, dt, thetas)
        mrows = probe_mse_along_path(x, dist, dt, thetas)
        crep = continuity_report(krows, mrows)
        rep = {
            "path": f"{a}->{b}",
            "start": named_theta(a).regime_coords,
            "end": named_theta(b).regime_coords,
            "continuity": crep,
            "kernel": krows,
            "probe_mse": mrows,
        }
        path_reports.append(rep)
        (out / f"path_{a}_to_{b}.json").write_text(
            json.dumps(rep, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[continuum] {a}->{b} continuous={crep['continuous_enough']} "
            f"lag {crep['mean_lag_start']:.3f}→{crep['mean_lag_end']:.3f} "
            f"amp_jump_ratio={crep['amp_jump_ratio']:.2f}",
            flush=True,
        )

    all_ok = all(r["continuity"]["continuous_enough"] for r in path_reports)
    agg = {
        "n_paths": len(path_reports),
        "all_paths_continuous_enough": bool(all_ok),
        "paths": [
            {
                "path": r["path"],
                "continuous_enough": r["continuity"]["continuous_enough"],
                "mean_lag_start": r["continuity"]["mean_lag_start"],
                "mean_lag_end": r["continuity"]["mean_lag_end"],
                "amp_jump_ratio": r["continuity"]["amp_jump_ratio"],
                "mse_step_max": r["continuity"].get("mse_step_max"),
            }
            for r in path_reports
        ],
        "interpretation": (
            "If continuous_enough=YES, regimes behave as points on a connected "
            "mechanism manifold under this Θ parameterization. "
            "Large amp_jump_ratio near normalize snap (row↔column) is expected "
            "and should be reported, not hidden."
        ),
    }
    (out / "AGGREGATE.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    (out / "AGGREGATE.md").write_text(
        "\n".join(
            [
                "# Unified regime continuum",
                "",
                f"**all_paths_continuous_enough:** `{all_ok}`",
                "",
                "| path | continuous | lag start→end | amp jump ratio |",
                "|---|---|---|---|",
                *[
                    f"| {p['path']} | {p['continuous_enough']} | "
                    f"{p['mean_lag_start']:.3f}→{p['mean_lag_end']:.3f} | "
                    f"{p['amp_jump_ratio']:.2f} |"
                    for p in agg["paths"]
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[continuum] DONE all_ok={all_ok}", flush=True)


if __name__ == "__main__":
    main()
