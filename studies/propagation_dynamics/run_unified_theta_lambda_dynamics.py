# -*- coding: utf-8 -*-
"""Θ(λ) dynamical continuum: wave → damped-wave → diffusion.

Primary path: telegrapher-inspired Θ(λ) with λ=0→wave, λ=1→diffusion.
Also probes wave→instantaneous and instantaneous→diffusion.

Example (run in your terminal if agent shell is unreliable):
  cd /home/bob/TRELLIS/HNF && PYTHONPATH=. \\
  python studies/propagation_dynamics/run_unified_theta_lambda_dynamics.py \\
    --output-dir outputs/propagation_dynamics/unified_theta_lambda_v1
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

from hnf.propagation_dynamics.unified.dynamics import (
    dynamics_along_path,
    path_continuity_gate,
)
from hnf.propagation_dynamics.unified.theta_paths import build_theta_path

PATHS = (
    "wave_to_diffusion",
    "wave_to_instantaneous",
    "instantaneous_to_diffusion",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--t", type=int, default=48)
    p.add_argument("--n-lambda", type=int, default=21)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/unified_theta_lambda_v1",
    )
    p.add_argument("--with-sst", action="store_true", help="Also probe MSE on one SST window")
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
    tgrid = torch.arange(args.t, dtype=torch.float32)
    x = (torch.sin(0.25 * tgrid)[None, :] * torch.randn(args.n, 1, generator=g)).to(device)
    x = x + 0.05 * torch.randn(args.n, args.t, generator=g).to(device)

    sst_x = sst_dist = None
    if args.with_sst:
        try:
            from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset

            ds = SSTSensorWindowDataset(split="val", max_windows=1, seed=args.seed)
            s0 = ds[0]
            sst_x = s0["x"].to(device)
            sst_dist = s0["dist_ij_km"].to(device)
        except Exception as e:
            print(f"[theta-lambda] SST skip: {e}", flush=True)

    summaries = []
    for kind in PATHS:
        path = build_theta_path(kind, n=args.n_lambda)
        print(f"[theta-lambda] path={kind} n={len(path)} …", flush=True)
        rows = dynamics_along_path(path, dist, dt, x=x)
        gate = path_continuity_gate(rows)
        # optional SST MSE curve on primary path
        sst_rows = None
        if sst_x is not None and kind == "wave_to_diffusion":
            sst_rows = dynamics_along_path(path, sst_dist, dt, x=sst_x)
        payload = {
            "path": kind,
            "gate": gate,
            "rows": rows,
            "sst_probe": [
                {"lambda": r["lambda"], "probe_mse": r["probe_mse"], "phase": r["phase"]}
                for r in (sst_rows or [])
            ],
        }
        (out / f"{kind}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        summaries.append({"path": kind, **gate})
        print(
            f"[theta-lambda] {kind} dynamical_space_pass={gate['dynamical_space_pass']} "
            f"phases={gate['phase_sequence'][0]}…{gate['phase_sequence'][-1]} "
            f"damped={gate['visits_damped_wave']} "
            f"lag {gate['mean_lag_start']:.3f}→{gate['mean_lag_end']:.3f}",
            flush=True,
        )

    primary = next(s for s in summaries if s["path"] == "wave_to_diffusion")
    agg = {
        "primary_path": "wave_to_diffusion",
        "dynamical_space_pass": bool(primary["dynamical_space_pass"]),
        "visits_damped_wave": bool(primary["visits_damped_wave"]),
        "paths": summaries,
        "interpretation": (
            "PASS means Θ(λ) realizes a continuous dynamical family with "
            "monotone lag collapse wave→diffusion and finite kernel/impulse changes. "
            "visits_damped_wave=YES supports an intermediate damped-wave phase "
            "(telegrapher proxy), not merely endpoint interpolation."
        ),
    }
    (out / "AGGREGATE.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Θ(λ) dynamical continuum",
        "",
        f"**primary wave→diffusion dynamical_space_pass:** `{agg['dynamical_space_pass']}`",
        f"**visits_damped_wave:** `{agg['visits_damped_wave']}`",
        "",
        "| path | dynamical_space | damped_wave | lag start→end |",
        "|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['path']} | {s['dynamical_space_pass']} | {s['visits_damped_wave']} | "
            f"{s['mean_lag_start']:.3f}→{s['mean_lag_end']:.3f} |"
        )
    lines.append("")
    (out / "AGGREGATE.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"[theta-lambda] DONE primary_pass={agg['dynamical_space_pass']} "
        f"damped={agg['visits_damped_wave']}",
        flush=True,
    )
    if not agg["dynamical_space_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
