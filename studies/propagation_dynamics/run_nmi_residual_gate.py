#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMI Prior-closure Principle III: residual classifier gate (v0, synthetic).

After fitting default form K_θ*, residual r = y - K_θ*[s] is labeled:
  noise | ansatz_mismatch | novelty_candidate

Labels (synth oracle):
  A) y = K_true + white noise          → expect noise / not novelty
  B) y = neighbor-form truth + noise   → expect ansatz_mismatch
  C) y = K_true + structured sinusoid outside family → novelty if gate-(c)

Gate-(c) requires: structured residual ∧ form-robust ∧ predictive holdout.

Writes outputs/nmi_track/residual_gate/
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

from studies.propagation_dynamics.run_nmi_form_robustness_sweep import FORMS, fit_form, kernel_response


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/residual_gate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-per-class", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--T", type=int, default=256)
    return p.parse_args()


def residual_structure(r: np.ndarray) -> dict:
    # lag-1 autocorr + spectral peakiness + late-window energy share
    r = r - r.mean()
    if r.std() < 1e-12:
        return {"acf1": 0.0, "peakiness": 0.0, "late_frac": 0.0, "structured": False}
    acf1 = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    spec = np.abs(np.fft.rfft(r)) ** 2
    peakiness = float(spec.max() / (spec.mean() + 1e-12))
    mid = len(r) // 2
    late_frac = float((r[mid:] ** 2).sum() / ((r ** 2).sum() + 1e-12))
    structured = bool(abs(acf1) > 0.2 and peakiness > 5.0)
    return {
        "acf1": acf1,
        "peakiness": peakiness,
        "late_frac": late_frac,
        "structured": structured,
    }


def classify(y: torch.Tensor, t: torch.Tensor, steps: int, rng: np.random.Generator) -> dict:
    # fit default form
    init = {"gamma": float(rng.uniform(0.2, 3.0)), "omega": float(rng.uniform(0.3, 5.0))}
    fit0 = fit_form(y, t, "gauss2_invr", steps, init)
    with torch.no_grad():
        yhat = kernel_response(t, torch.tensor(fit0["gamma"]), torch.tensor(fit0["omega"]), "gauss2_invr")
    r = (y - yhat).detach().cpu().numpy()
    st = residual_structure(r)

    # Only compare residuals across *viable* neighbors (MSE not collapsed).
    # Collapsed 1/r² fits must not veto form-robust novelty.
    viable = ("exp1_invr", "gauss2_invr_noosc")
    res_corrs = []
    neighbor_mses = []
    for form in viable:
        init2 = {"gamma": float(rng.uniform(0.2, 3.0)), "omega": float(rng.uniform(0.3, 5.0))}
        fitn = fit_form(y, t, form, steps, init2)
        neighbor_mses.append(fitn["mse"])
        with torch.no_grad():
            y2 = kernel_response(t, torch.tensor(fitn["gamma"]), torch.tensor(fitn["omega"]), form)
        r2 = (y - y2).detach().cpu().numpy()
        if r.std() > 1e-8 and r2.std() > 1e-8:
            res_corrs.append(float(np.corrcoef(r, r2)[0, 1]))
    mean_corr = float(np.mean(res_corrs)) if res_corrs else float("nan")
    # Misspecification signal: a viable neighbor fits *much* better than default
    best_neighbor = float(min(neighbor_mses)) if neighbor_mses else float("inf")
    default_worse = bool(fit0["mse"] > 1.8 * max(best_neighbor, 1e-12))
    robust = bool(res_corrs and mean_corr > 0.45)

    # Predictive: fit on early half; score late-half residual energy
    mid = y.numel() // 2
    y_tr, y_te = y[:mid], y[mid:]
    t_tr, t_te = t[:mid], t[mid:]
    fit_tr = fit_form(y_tr, t_tr, "gauss2_invr", steps, init)
    with torch.no_grad():
        pred_te = kernel_response(
            t_te, torch.tensor(fit_tr["gamma"]), torch.tensor(fit_tr["omega"]), "gauss2_invr"
        )
    te_mse = float(torch.mean((pred_te - y_te) ** 2))
    tr_mse = fit_tr["mse"]
    # Novelty often lives late: large late residual after early-fit
    predictive_leftover = bool(te_mse > 3.0 * max(tr_mse, 1e-8) or st["late_frac"] > 0.55)

    # Decision tree (v1)
    if default_worse and not (st["structured"] and predictive_leftover and robust):
        label = "ansatz_mismatch"
    elif not st["structured"]:
        label = "noise"
    elif st["structured"] and robust and predictive_leftover and not default_worse:
        label = "novelty_candidate"
    elif not robust or default_worse:
        label = "ansatz_mismatch"
    else:
        label = "ansatz_mismatch"

    return {
        "fit_mse": fit0["mse"],
        "label": label,
        "structure": st,
        "residual_form_corr_mean": mean_corr,
        "robust": robust,
        "default_worse_than_neighbor": default_worse,
        "best_neighbor_mse": best_neighbor,
        "te_mse": te_mse,
        "tr_mse": tr_mse,
        "predictive_leftover": predictive_leftover,
    }


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t = torch.linspace(0.0, 8.0, args.T)
    rows = []

    for i in range(args.n_per_class):
        gt = {"gamma": float(rng.uniform(0.3, 2.5)), "omega": float(rng.uniform(0.5, 4.0))}
        with torch.no_grad():
            y0 = kernel_response(t, torch.tensor(gt["gamma"]), torch.tensor(gt["omega"]), "gauss2_invr")

        # A noise
        yA = y0 + 0.05 * torch.randn_like(y0)
        gA = classify(yA, t, args.steps, rng)
        rows.append({"class": "A_noise", "i": i, **gA, "oracle": "noise"})

        # B neighbor-form truth
        with torch.no_grad():
            yB0 = kernel_response(t, torch.tensor(gt["gamma"]), torch.tensor(gt["omega"]), "exp1_invr")
        yB = yB0 + 0.05 * torch.randn_like(yB0)
        gB = classify(yB, t, args.steps, rng)
        rows.append({"class": "B_wrong_form", "i": i, **gB, "oracle": "ansatz_mismatch"})

        # C structured novelty: additive late sinusoid not in family
        yC = y0.clone()
        late = (t > 3.0).float()
        yC = yC + 0.35 * late * torch.sin(12.0 * t)
        yC = yC + 0.03 * torch.randn_like(yC)
        gC = classify(yC, t, args.steps, rng)
        rows.append({"class": "C_novelty", "i": i, **gC, "oracle": "novelty_candidate"})

    # confusion
    labels = ["noise", "ansatz_mismatch", "novelty_candidate"]
    conf = {o: {p: 0 for p in labels} for o in labels}
    for r in rows:
        conf[r["oracle"]][r["label"]] += 1

    def recall(oracle: str, pred: str) -> float:
        sub = [r for r in rows if r["oracle"] == oracle]
        if not sub:
            return float("nan")
        return float(np.mean([r["label"] == pred for r in sub]))

    summary = {
        "confusion": conf,
        "recall_noise": recall("noise", "noise"),
        "recall_ansatz": recall("ansatz_mismatch", "ansatz_mismatch"),
        "recall_novelty": recall("novelty_candidate", "novelty_candidate"),
        "n": len(rows),
        "version": "v1",
        "note": "v1: viable-neighbor residuals only; late-energy novelty cue.",
    }
    (out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Residual gate v1 (Principle III, synthetic)",
        "",
        f"Recall noise→noise: {summary['recall_noise']:.2f}",
        f"Recall wrong-form→ansatz: {summary['recall_ansatz']:.2f}",
        f"Recall novelty→novelty: {summary['recall_novelty']:.2f}",
        "",
        "Confusion (oracle \\ pred):",
        "```",
        json.dumps(conf, indent=2),
        "```",
        "",
        "Rule: real leftovers need gate-(c) before discovery language.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
