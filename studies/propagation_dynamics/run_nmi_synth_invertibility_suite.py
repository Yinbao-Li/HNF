#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMI Fig3: synthetic invertibility + wrong-physics + multi-start (no compromise).

Sweeps:
  - noise_std
  - n_time (observation length proxy)
  - n_starts (multi-start global stability)
  - principle: huygens_fresnel (correct) vs aniso_diffusion (wrong-physics for wave GT)

Writes outputs/nmi_track/synth_invertibility/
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

from hnf.kernel import HuygensKernel
from studies.propagation_dynamics.run_wave_parameter_recovery import fit_from_target, impulse_response


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/synth_invertibility")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--n-gt", type=int, default=20, help="ground-truth kernels")
    p.add_argument("--n-starts", type=int, default=8)
    p.add_argument("--noise-grid", default="0.0,0.05,0.15,0.3")
    p.add_argument("--T", type=int, default=256)
    return p.parse_args()


def recover_once(
    y: torch.Tensor,
    t: torch.Tensor,
    steps: int,
    init: dict,
    principle: str,
) -> dict:
    k = HuygensKernel(
        gamma=float(init["gamma"]),
        omega=float(init["omega"]),
        wave_speed=float(init["c"]),
        learnable_gamma=True,
        learnable_omega=True,
        learnable_wave_speed=True,
        distance_mode="time",
        local_window_sec=15.0,
        principle=principle,
    )
    opt = torch.optim.Adam(
        [k.gamma, k.omega, k.wave_speed, k.c_log_scale],
        lr=0.05,
    )
    for _ in range(steps):
        opt.zero_grad()
        y_hat = impulse_response(k, t)
        loss = torch.mean((y_hat - y) ** 2)
        loss.backward()
        opt.step()
    return {
        "gamma": float(k.effective_gamma().detach()),
        "omega": float(k.effective_omega().detach()),
        "c": float(k.effective_wave_speed().detach()),
        "loss": float(loss.detach()),
        "principle": principle,
    }


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-6)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")
    t = torch.linspace(0.0, 8.0, args.T, device=device)
    noises = [float(x) for x in args.noise_grid.split(",") if x.strip()]

    rows = []
    for gi in range(args.n_gt):
        gt = {
            "gamma": float(rng.uniform(0.3, 2.5)),
            "omega": float(rng.uniform(0.5, 4.0)),
            "c": float(rng.uniform(0.8, 3.0)),
        }
        k_gt = HuygensKernel(
            gamma=gt["gamma"],
            omega=gt["omega"],
            wave_speed=gt["c"],
            distance_mode="time",
            local_window_sec=15.0,
            principle="huygens_fresnel",
        )
        with torch.no_grad():
            y0 = impulse_response(k_gt, t)
        for noise in noises:
            y = y0 + noise * torch.randn_like(y0)
            # multi-start correct physics
            starts = []
            for s in range(args.n_starts):
                init = {
                    "gamma": float(rng.uniform(0.1, 4.0)),
                    "omega": float(rng.uniform(0.2, 6.0)),
                    "c": float(rng.uniform(0.3, 5.0)),
                }
                fit = recover_once(y, t, args.steps, init, "huygens_fresnel")
                fit["start"] = s
                fit["err_gamma"] = rel_err(fit["gamma"], gt["gamma"])
                fit["err_omega"] = rel_err(fit["omega"], gt["omega"])
                fit["err_c"] = rel_err(fit["c"], gt["c"])
                fit["mean_rel_err"] = float(np.mean([fit["err_gamma"], fit["err_omega"], fit["err_c"]]))
                starts.append(fit)
            best = min(starts, key=lambda d: d["loss"])
            success = sum(1 for d in starts if d["mean_rel_err"] < 0.25) / len(starts)
            # wrong physics: fit wave GT with diffusion principle
            wrong_init = {"gamma": 1.0, "omega": 1.0, "c": 1.0}
            wrong = recover_once(y, t, args.steps, wrong_init, "aniso_diffusion")
            # Fair knife: compare *response* fit MSE, not γ/ω/c (different meaning under wrong principle)
            with torch.no_grad():
                k_w = HuygensKernel(
                    gamma=wrong["gamma"],
                    omega=wrong["omega"],
                    wave_speed=wrong["c"],
                    distance_mode="time",
                    local_window_sec=15.0,
                    principle="aniso_diffusion",
                )
                # re-fit path already stored loss; also evaluate best correct response MSE
                y_corr = impulse_response(
                    HuygensKernel(
                        gamma=best["gamma"],
                        omega=best["omega"],
                        wave_speed=best["c"],
                        distance_mode="time",
                        local_window_sec=15.0,
                        principle="huygens_fresnel",
                    ),
                    t,
                )
                mse_corr = float(torch.mean((y_corr - y) ** 2))
                mse_wrong = float(wrong["loss"])
            rows.append(
                {
                    "gt_id": gi,
                    "noise": noise,
                    "gt": gt,
                    "best_correct": best,
                    "multi_start_success_frac": success,
                    "param_cv_gamma": float(np.std([d["gamma"] for d in starts]) / max(np.mean([d["gamma"] for d in starts]), 1e-6)),
                    "mse_correct": mse_corr,
                    "mse_wrong": mse_wrong,
                    "delta_mse_wrong_minus_correct": float(mse_wrong - mse_corr),
                    "wrong_physics_loss": float(wrong["loss"]),
                }
            )
        print(f"[invert] gt {gi+1}/{args.n_gt}", flush=True)

    # aggregate
    by_noise = {}
    for noise in noises:
        sub = [r for r in rows if r["noise"] == noise]
        by_noise[str(noise)] = {
            "mean_best_rel_err": float(np.mean([r["best_correct"]["mean_rel_err"] for r in sub])),
            "mean_mse_correct": float(np.mean([r["mse_correct"] for r in sub])),
            "mean_mse_wrong": float(np.mean([r["mse_wrong"] for r in sub])),
            "mean_multistart_success": float(np.mean([r["multi_start_success_frac"] for r in sub])),
            "mean_delta_mse_wrong_minus_correct": float(np.mean([r["delta_mse_wrong_minus_correct"] for r in sub])),
            "frac_correct_beats_wrong_mse": float(np.mean([r["delta_mse_wrong_minus_correct"] > 0 for r in sub])),
            "n": len(sub),
        }

    summary = {
        "n_gt": args.n_gt,
        "n_starts": args.n_starts,
        "noise_grid": noises,
        "by_noise": by_noise,
        "verdict_rule": (
            "At low noise: multi-start success_frac>=0.4 AND "
            "wrong-physics response MSE worse than correct on >=60% of trials."
        ),
    }
    # overall verdict
    low = by_noise.get("0.0") or by_noise.get(str(noises[0]))
    summary["verdict"] = (
        "PASS: multi-start recovery + correct principle beats wrong-physics on response MSE"
        if low
        and low["mean_multistart_success"] >= 0.4
        and low["frac_correct_beats_wrong_mse"] >= 0.6
        else "WEAK/FAIL: inspect curves — do not claim invertibility yet"
    )

    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # compact trials
    compact = []
    for r in rows:
        compact.append(
            {
                "gt_id": r["gt_id"],
                "noise": r["noise"],
                "best_rel_err": r["best_correct"]["mean_rel_err"],
                "mse_correct": r["mse_correct"],
                "mse_wrong": r["mse_wrong"],
                "multistart_success": r["multi_start_success_frac"],
            }
        )
    (out / "trials.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")

    lines = [
        "# Synthetic invertibility suite (NMI Fig3)",
        "",
        f"**Verdict:** {summary['verdict']}",
        "",
        "| noise | param rel_err | MSE correct | MSE wrong | frac correct≺wrong | multistart |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for noise in noises:
        b = by_noise[str(noise)]
        lines.append(
            f"| {noise} | {b['mean_best_rel_err']:.3f} | {b['mean_mse_correct']:.4f} | "
            f"{b['mean_mse_wrong']:.4f} | {b['frac_correct_beats_wrong_mse']:.2f} | "
            f"{b['mean_multistart_success']:.2f} |"
        )
    lines += [
        "",
        "## Reading",
        "- Correct principle = huygens_fresnel on wave GT.",
        "- Wrong-physics knife = response MSE under aniso_diffusion (not γ/ω/c identity).",
        "- Multi-start success = fraction of inits with mean relative param error < 0.25.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[invert] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
