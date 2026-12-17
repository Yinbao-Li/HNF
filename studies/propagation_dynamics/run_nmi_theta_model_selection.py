#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMI Prior-closure Principle II: |θ| via nested models + AIC/BIC + collinearity.

Wave nested sets on synthetic impulse responses (GT = gauss2_invr):
  M1: {γ}
  M2: {γ, ω}
  M3: {γ, ω} with free amplitude scale a  (proxy for extra gain param)

Select by AIC/BIC on residual MSE; report multi-start CV and pairwise corr of θ.

Rheology K selection is stubbed to call existing Prony/library path when available.

Writes outputs/nmi_track/theta_selection/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from studies.propagation_dynamics.run_nmi_form_robustness_sweep import kernel_response, softplus_inv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/theta_selection")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-gt", type=int, default=20)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--n-starts", type=int, default=4)
    return p.parse_args()


def nll_mse(mse: float, n: int) -> float:
    # Gaussian NLL up to const: (n/2) log(mse)
    return 0.5 * n * math.log(max(mse, 1e-12))


def aic_bic(mse: float, n: int, k: int) -> tuple[float, float]:
    nll = nll_mse(mse, n)
    return 2 * k + 2 * nll, k * math.log(n) + 2 * nll


def fit_nested(y, t, model: str, steps: int, init: dict) -> dict:
    params = {}
    if model == "gamma_only":
        g = torch.nn.Parameter(torch.tensor(softplus_inv(init["gamma"])))
        w_fixed = float(init.get("omega_fixed", 1.0))
        opt = torch.optim.Adam([g], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            gamma = F.softplus(g) + 1e-4
            yhat = kernel_response(t, gamma, torch.tensor(w_fixed, device=t.device), "gauss2_invr")
            loss = torch.mean((yhat - y) ** 2)
            loss.backward()
            opt.step()
        gamma = float((F.softplus(g) + 1e-4).detach())
        with torch.no_grad():
            yhat = kernel_response(t, torch.tensor(gamma), torch.tensor(w_fixed), "gauss2_invr")
            mse = float(torch.mean((yhat - y) ** 2))
        return {"model": model, "k": 1, "mse": mse, "theta": {"gamma": gamma, "omega": w_fixed}}

    if model == "gamma_omega":
        g = torch.nn.Parameter(torch.tensor(softplus_inv(init["gamma"])))
        w = torch.nn.Parameter(torch.tensor(softplus_inv(init["omega"])))
        opt = torch.optim.Adam([g, w], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            gamma = F.softplus(g) + 1e-4
            omega = F.softplus(w) + 1e-4
            yhat = kernel_response(t, gamma, omega, "gauss2_invr")
            loss = torch.mean((yhat - y) ** 2)
            loss.backward()
            opt.step()
        gamma = float((F.softplus(g) + 1e-4).detach())
        omega = float((F.softplus(w) + 1e-4).detach())
        with torch.no_grad():
            yhat = kernel_response(t, torch.tensor(gamma), torch.tensor(omega), "gauss2_invr")
            mse = float(torch.mean((yhat - y) ** 2))
        return {"model": model, "k": 2, "mse": mse, "theta": {"gamma": gamma, "omega": omega}}

    if model == "gamma_omega_amp":
        g = torch.nn.Parameter(torch.tensor(softplus_inv(init["gamma"])))
        w = torch.nn.Parameter(torch.tensor(softplus_inv(init["omega"])))
        a = torch.nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.Adam([g, w, a], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            gamma = F.softplus(g) + 1e-4
            omega = F.softplus(w) + 1e-4
            amp = torch.exp(a.clamp(-3, 3))
            yhat = amp * kernel_response(t, gamma, omega, "gauss2_invr")
            loss = torch.mean((yhat - y) ** 2)
            loss.backward()
            opt.step()
        gamma = float((F.softplus(g) + 1e-4).detach())
        omega = float((F.softplus(w) + 1e-4).detach())
        amp = float(torch.exp(a.clamp(-3, 3)).detach())
        with torch.no_grad():
            yhat = amp * kernel_response(t, torch.tensor(gamma), torch.tensor(omega), "gauss2_invr")
            mse = float(torch.mean((yhat - y) ** 2))
        return {
            "model": model,
            "k": 3,
            "mse": mse,
            "theta": {"gamma": gamma, "omega": omega, "amp": amp},
        }
    raise ValueError(model)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t = torch.linspace(0.0, 8.0, args.T)
    models = ["gamma_only", "gamma_omega", "gamma_omega_amp"]
    rows = []
    for gi in range(args.n_gt):
        gt = {"gamma": float(rng.uniform(0.3, 2.5)), "omega": float(rng.uniform(0.5, 4.0))}
        with torch.no_grad():
            y0 = kernel_response(t, torch.tensor(gt["gamma"]), torch.tensor(gt["omega"]), "gauss2_invr")
        y = y0 + args.noise * torch.randn_like(y0)
        n = int(y.numel())
        for model in models:
            best = None
            thetas = []
            for _ in range(args.n_starts):
                init = {
                    "gamma": float(rng.uniform(0.1, 4.0)),
                    "omega": float(rng.uniform(0.2, 6.0)),
                    "omega_fixed": 1.5,
                }
                fit = fit_nested(y, t, model, args.steps, init)
                thetas.append(fit["theta"])
                if best is None or fit["mse"] < best["mse"]:
                    best = fit
            assert best is not None
            aic, bic = aic_bic(best["mse"], n, best["k"])
            # multi-start CV on gamma
            gammas = [th["gamma"] for th in thetas]
            g_cv = float(np.std(gammas) / (np.mean(gammas) + 1e-8))
            row = {
                "gt_id": gi,
                **{f"gt_{k}": v for k, v in gt.items()},
                "model": model,
                "k": best["k"],
                "mse": best["mse"],
                "aic": aic,
                "bic": bic,
                "gamma_cv": g_cv,
                "theta": best["theta"],
            }
            # collinearity proxy for 2-param model
            if model == "gamma_omega" and len(thetas) >= 3:
                G = np.array([th["gamma"] for th in thetas])
                W = np.array([th["omega"] for th in thetas])
                if G.std() > 1e-8 and W.std() > 1e-8:
                    row["corr_gamma_omega_multistart"] = float(np.corrcoef(G, W)[0, 1])
            rows.append(row)

    # mean IC by model
    by = {}
    for model in models:
        sub = [r for r in rows if r["model"] == model]
        by[model] = {
            "aic_mean": float(np.mean([r["aic"] for r in sub])),
            "bic_mean": float(np.mean([r["bic"] for r in sub])),
            "mse_mean": float(np.mean([r["mse"] for r in sub])),
            "gamma_cv_mean": float(np.mean([r["gamma_cv"] for r in sub])),
            "k": sub[0]["k"],
            "n": len(sub),
        }
    best_aic = min(by.items(), key=lambda kv: kv[1]["aic_mean"])[0]
    best_bic = min(by.items(), key=lambda kv: kv[1]["bic_mean"])[0]
    summary = {
        "by_model": by,
        "selected_aic": best_aic,
        "selected_bic": best_bic,
        "rule": "Prefer BIC for small-n scientific |θ|; require gamma_cv not >>1 (identifiability).",
    }
    (out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# θ model selection (Principle II)",
        "",
        f"Selected by AIC: `{best_aic}`; by BIC: `{best_bic}`",
        "",
        "| model | k | MSE | AIC | BIC | γ CV |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        b = by[model]
        lines.append(
            f"| `{model}` | {b['k']} | {b['mse_mean']:.4g} | {b['aic_mean']:.1f} | "
            f"{b['bic_mean']:.1f} | {b['gamma_cv_mean']:.3f} |"
        )
    lines += [
        "",
        "Rheology K: run domain-specific Prony IC in SI (not frozen at 8).",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
