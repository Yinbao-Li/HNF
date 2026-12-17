#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMI Prior-closure Principle I: kernel *form* robustness sweep.

GT responses are generated with the default wave Ansatz
  K0: exp(-γ r²) / (r+ε) · cos(ω r)   (causal lag r≥0)
and refit under neighbor forms. Reports:
  - response MSE under each form
  - θ recovery when form matches (or remapped)
  - intervention consistency: sign/correlation of Δy under do(γ↑)

This is *same-family neighbors*, complementary to principle-level wrong-physics
in run_nmi_synth_invertibility_suite.py.

Writes outputs/nmi_track/form_robustness/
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


FORMS = (
    "gauss2_invr",  # default
    "exp1_invr",
    "gauss2_invr2",
    "exp1_invr2",
    "gauss2_invr_noosc",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/form_robustness")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-gt", type=int, default=24)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--n-starts", type=int, default=4)
    return p.parse_args()


def kernel_response(t: torch.Tensor, gamma: torch.Tensor, omega: torch.Tensor, form: str, eps: float = 1e-6) -> torch.Tensor:
    """Impulse response on 1-D causal lag grid (source at t=0)."""
    T = t.numel()
    r = t.clamp_min(0.0)  # lag from 0
    if form == "gauss2_invr":
        amp = torch.exp(-gamma * r * r) / (r + eps)
        phase = torch.cos(omega * r)
    elif form == "exp1_invr":
        amp = torch.exp(-gamma * r) / (r + eps)
        phase = torch.cos(omega * r)
    elif form == "gauss2_invr2":
        amp = torch.exp(-gamma * r * r) / (r * r + eps)
        phase = torch.cos(omega * r)
    elif form == "exp1_invr2":
        amp = torch.exp(-gamma * r) / (r * r + eps)
        phase = torch.cos(omega * r)
    elif form == "gauss2_invr_noosc":
        amp = torch.exp(-gamma * r * r) / (r + eps)
        phase = torch.ones_like(r)
    else:
        raise ValueError(form)
    # Causal Green applied to unit impulse at 0 → response = K(t,0)
    y = amp * phase
    y = y.clone()
    y[0] = 0.0  # no self instantaneous for display stability
    return y


def softplus_inv(x: float) -> float:
    # stable inverse softplus for positive init
    x = max(float(x), 1e-4)
    return float(np.log(np.expm1(x)))


def fit_form(
    y: torch.Tensor,
    t: torch.Tensor,
    form: str,
    steps: int,
    init: dict,
) -> dict:
    g = torch.nn.Parameter(torch.tensor(softplus_inv(init["gamma"])))
    w = torch.nn.Parameter(torch.tensor(softplus_inv(max(init["omega"], 1e-3))))
    opt = torch.optim.Adam([g, w], lr=0.05)
    last = None
    for _ in range(steps):
        opt.zero_grad()
        gamma = torch.nn.functional.softplus(g) + 1e-4
        omega = torch.nn.functional.softplus(w) + 1e-4
        yhat = kernel_response(t, gamma, omega, form)
        loss = torch.mean((yhat - y) ** 2)
        loss.backward()
        opt.step()
        last = loss
    gamma = float((torch.nn.functional.softplus(g) + 1e-4).detach())
    omega = float((torch.nn.functional.softplus(w) + 1e-4).detach())
    with torch.no_grad():
        yhat = kernel_response(t, torch.tensor(gamma), torch.tensor(omega), form)
        mse = float(torch.mean((yhat - y) ** 2))
    return {"gamma": gamma, "omega": omega, "mse": mse, "form": form}


def intervention_delta(
    t: torch.Tensor,
    gamma: float,
    omega: float,
    form: str,
    dlog_gamma: float = 0.3,
) -> torch.Tensor:
    g0 = torch.tensor(gamma)
    w0 = torch.tensor(omega)
    y0 = kernel_response(t, g0, w0, form)
    y1 = kernel_response(t, g0 * float(np.exp(dlog_gamma)), w0, form)
    return y1 - y0


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(a.norm() * b.norm()) + 1e-12
    return float((a * b).sum() / den)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t = torch.linspace(0.0, 8.0, args.T)
    gt_form = "gauss2_invr"

    rows = []
    for gi in range(args.n_gt):
        gt = {
            "gamma": float(rng.uniform(0.3, 2.5)),
            "omega": float(rng.uniform(0.5, 4.0)),
        }
        with torch.no_grad():
            y0 = kernel_response(t, torch.tensor(gt["gamma"]), torch.tensor(gt["omega"]), gt_form)
        y = y0 + args.noise * torch.randn_like(y0)
        # true intervention on GT form
        dy_true = intervention_delta(t, gt["gamma"], gt["omega"], gt_form)

        for form in FORMS:
            best = None
            for s in range(args.n_starts):
                init = {
                    "gamma": float(rng.uniform(0.1, 4.0)),
                    "omega": float(rng.uniform(0.2, 6.0)),
                }
                fit = fit_form(y, t, form, args.steps, init)
                if best is None or fit["mse"] < best["mse"]:
                    best = fit
            assert best is not None
            dy_hat = intervention_delta(t, best["gamma"], best["omega"], form)
            row = {
                "gt_id": gi,
                "gt_gamma": gt["gamma"],
                "gt_omega": gt["omega"],
                "fit_form": form,
                "mse": best["mse"],
                "gamma_hat": best["gamma"],
                "omega_hat": best["omega"],
                "gamma_rel_err": abs(best["gamma"] - gt["gamma"]) / max(gt["gamma"], 1e-6),
                "omega_rel_err": abs(best["omega"] - gt["omega"]) / max(gt["omega"], 1e-6),
                "intervention_corr": corr(dy_true, dy_hat),
                "same_form": form == gt_form,
            }
            rows.append(row)

    # Aggregate
    by_form = {}
    for form in FORMS:
        sub = [r for r in rows if r["fit_form"] == form]
        by_form[form] = {
            "mse_mean": float(np.mean([r["mse"] for r in sub])),
            "mse_std": float(np.std([r["mse"] for r in sub])),
            "intervention_corr_mean": float(np.mean([r["intervention_corr"] for r in sub])),
            "intervention_corr_std": float(np.std([r["intervention_corr"] for r in sub])),
            "gamma_rel_err_mean": float(np.mean([r["gamma_rel_err"] for r in sub])),
            "omega_rel_err_mean": float(np.mean([r["omega_rel_err"] for r in sub])),
            "n": len(sub),
        }

    default_mse = by_form[gt_form]["mse_mean"]
    # Pass if neighbor forms keep intervention_corr high OR we honestly report sensitivity
    neighbor_corrs = [by_form[f]["intervention_corr_mean"] for f in FORMS if f != gt_form]
    min_neighbor = float(min(neighbor_corrs)) if neighbor_corrs else float("nan")
    verdict = {
        "gt_form": gt_form,
        "default_mse": default_mse,
        "min_neighbor_intervention_corr": min_neighbor,
        "pass_robust_intervention": bool(min_neighbor >= 0.7),
        "note": (
            "PASS if do(γ) Δy correlation ≥0.7 under all neighbor forms; "
            "else REPORT sensitivity (do not claim form-invariant science)."
        ),
    }

    (out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {"by_form": by_form, "verdict": verdict, "n_gt": args.n_gt, "noise": args.noise}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Form robustness sweep (Principle I)",
        "",
        f"GT form: `{gt_form}`; noise={args.noise}; n_gt={args.n_gt}",
        "",
        f"Verdict: **{'PASS' if verdict['pass_robust_intervention'] else 'SENSITIVE'}** "
        f"(min neighbor intervention corr = {min_neighbor:.3f})",
        "",
        "| fit form | MSE↓ | interv corr↑ | γ relerr | ω relerr |",
        "|---|---:|---:|---:|---:|",
    ]
    for form in FORMS:
        b = by_form[form]
        mark = " ← GT" if form == gt_form else ""
        lines.append(
            f"| `{form}`{mark} | {b['mse_mean']:.4g} | {b['intervention_corr_mean']:.3f} | "
            f"{b['gamma_rel_err_mean']:.3f} | {b['omega_rel_err_mean']:.3f} |"
        )
    lines += [
        "",
        "Scientific rule: if SENSITIVE, demote form-invariant claims; keep derivation + report table.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
