#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Domain II sanity: synthetic stimulated-field invertibility.

Forward identity (GT-init) is exact; failure mode was free gain absorbing
amplitude while θ collapsed. Protocol:
  - RMS-normalize target
  - fit θ with gain≡1 (shape match via rel L2 + anti-corr)
  - optional closed-form gain check after θ fit
  - multi-start

Writes outputs/nmi_track/dandi_synth_invertibility/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.stim_neural_field import StimGreenProbe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/dandi_synth_invertibility")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--n-starts", type=int, default=4)
    p.add_argument("--T", type=int, default=80)
    p.add_argument("--C", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument(
        "--principle",
        default="damped_wave",
        choices=("diffusion", "damped_wave", "hybrid"),
    )
    return p.parse_args()


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.reshape(-1)
    b = b.reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean().sqrt().clamp_min(1e-6)


def fit_theta(
    y: torch.Tensor,
    stim: torch.Tensor,
    xyz: torch.Tensor,
    stim_xyz: torch.Tensor,
    dt: float,
    principle: str,
    steps: int,
    init: dict,
    lr: float = 5e-2,
) -> dict:
    C = xyz.shape[0]
    model = StimGreenProbe(principle=principle, n_channels=C, **init)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    for _ in range(steps):
        opt.zero_grad()
        field = model.propagate(stim, xyz, stim_xyz, dt=dt)
        # unit-RMS field vs unit-RMS target (gain closed-form after)
        pred = field / _rms(field)
        rel = torch.norm(pred - y) / (torch.norm(y) + 1e-6)
        loss = rel + 0.25 * (1.0 - _corr(pred, y))
        loss.backward()
        opt.step()
        if best is None or float(loss.detach()) < best["loss"]:
            with torch.no_grad():
                field_b = model.propagate(stim, xyz, stim_xyz, dt=dt)
                # closed-form gain on raw field
                g = (field_b * y).sum() / (field_b.pow(2).sum() + 1e-8)
                pred_g = field_b * g
            best = {
                "loss": float(loss.detach()),
                "rel_l2": float(torch.norm(pred_g - y) / (torch.norm(y) + 1e-6)),
                "pearson": float(_corr(pred_g, y).detach()),
                "theta": model.readable_theta(),
                "gain": float(g.detach()),
            }
    assert best is not None
    return best


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []

    for i in range(args.n_trials):
        xyz_np = rng.normal(size=(args.C, 3)).astype(np.float32)
        xyz_np /= np.linalg.norm(xyz_np, axis=1, keepdims=True) + 1e-6
        stim_xyz_np = xyz_np[0]
        t = np.linspace(0, 0.4, args.T, dtype=np.float32)
        dt = float(t[1] - t[0])
        stim_np = np.exp(-0.5 * ((t - 0.05) / 0.01) ** 2).astype(np.float32)
        gt_theta = {
            "gamma": float(rng.uniform(0.3, 1.2)),
            "eta": float(rng.uniform(0.5, 2.0)),
            "omega": float(rng.uniform(1.0, 4.0)),
            "c": float(rng.uniform(0.8, 2.0)),
            "D": float(rng.uniform(0.5, 2.5)),
            "pi": float(rng.uniform(0.3, 0.7)),
        }
        xyz = torch.tensor(xyz_np)
        stim_xyz = torch.tensor(stim_xyz_np)
        stim = torch.tensor(stim_np[None])
        gt = StimGreenProbe(principle=args.principle, n_channels=args.C, **gt_theta)
        with torch.no_grad():
            y0 = gt.propagate(stim, xyz, stim_xyz, dt=dt)
            y0 = y0 / _rms(y0)
            y = y0 + args.noise * torch.randn_like(y0)

        best = None
        for s in range(args.n_starts):
            init = {
                "gamma": float(rng.uniform(0.2, 1.5)),
                "eta": float(rng.uniform(0.3, 2.5)),
                "omega": float(rng.uniform(0.5, 5.0)),
                "c": float(rng.uniform(0.5, 2.5)),
                "D": float(rng.uniform(0.3, 3.0)),
                "pi": float(rng.uniform(0.2, 0.8)),
            }
            fit = fit_theta(y, stim, xyz, stim_xyz, dt, args.principle, args.steps, init)
            if best is None or fit["rel_l2"] < best["rel_l2"]:
                best = fit
        assert best is not None
        th_gt = gt.readable_theta()
        th_hat = best["theta"]
        rows.append(
            {
                "trial": i,
                "rel_l2": best["rel_l2"],
                "pearson": best["pearson"],
                "gain": best["gain"],
                "gt": th_gt,
                "hat": th_hat,
                "gamma_rel_err": abs(th_hat["gamma"] - th_gt["gamma"]) / max(th_gt["gamma"], 1e-6),
                "eta_rel_err": abs(th_hat["eta"] - th_gt["eta"]) / max(th_gt["eta"], 1e-6),
                "omega_rel_err": abs(th_hat["omega"] - th_gt["omega"]) / max(th_gt["omega"], 1e-6),
                "c_rel_err": abs(th_hat["c"] - th_gt["c"]) / max(th_gt["c"], 1e-6),
            }
        )

    mean_rel = float(np.mean([r["rel_l2"] for r in rows]))
    mean_r = float(np.nanmean([r["pearson"] for r in rows]))
    mean_g = float(np.mean([r["gamma_rel_err"] for r in rows]))
    summary = {
        "principle": args.principle,
        "mean_rel_l2": mean_rel,
        "mean_pearson": mean_r,
        "mean_gamma_rel_err": mean_g,
        "pass": bool(mean_rel < 0.25 and mean_r > 0.85),
        "n_trials": args.n_trials,
        "n_starts": args.n_starts,
        "noise": args.noise,
        "note": "RMS-normalized fit; closed-form gain; multi-start. Forward GT-init is exact.",
    }
    (out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"# DANDI synth invertibility ({args.principle})",
        "",
        f"mean rel L2={mean_rel:.3f}  pearson={mean_r:.3f}  "
        f"γ relerr={mean_g:.3f}  **{'PASS' if summary['pass'] else 'FAIL'}**",
        "",
        "Protocol: RMS normalize + gain≡1 during θ fit + closed-form gain + multi-start.",
        "If FAIL on θ but pearson high: shape OK, parameter identifiability weak.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
