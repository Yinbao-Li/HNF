# -*- coding: utf-8 -*-
"""Paper figures for Propagation Dynamics (Nature-sister packaging).

Reads existing JSON aggregates; writes PNG under docs/propagation_dynamics/figures/propagation_dynamics/.

  PYTHONPATH=. python studies/propagation_dynamics/plot_propagation_dynamics_paper_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/propagation_dynamics/figures/propagation_dynamics"
OUT.mkdir(parents=True, exist_ok=True)


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def fig1_regime_ranking():
    merged = _load(ROOT / "outputs/propagation_dynamics/eeg_regime_ablation_merged/summary_pooled.json")
    if not merged:
        return
    ranking = merged["ranking"]
    names = [r["prior"] for r in ranking]
    mse = [r["mse"] for r in ranking]
    rel = [r["boot_rel_geom"]["mean"] for r in ranking]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
    y = np.arange(len(names))
    ax[0].barh(y, mse, color="#2c6eaf")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Probe MSE")
    ax[0].set_title("A  Regime ranking (MSE)")
    ax[1].barh(y, rel, color="#c4543a")
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(names)
    ax[1].invert_yaxis()
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_xlabel("Relative geom-null gain")
    ax[1].set_title("B  Geometry sensitivity")
    fig.savefig(OUT / "fig1_eeg_regime_ranking.png", dpi=200)
    plt.close(fig)


def fig2_cf_gates():
    hard = _load(ROOT / "outputs/propagation_dynamics/eeg_instantaneous_harden_v1/summary_pooled.json")
    if not hard:
        return
    labels = ["vs α≡1", "channel\nshuffle", "geom\nrefit", "CF wrong\ngeom", "CF permute\nα"]
    keys = ["boot_ones", "boot_wave", "boot_geom_refit", "boot_cf_wrong_geom", "boot_cf_alpha_perm"]
    means = [hard[k]["mean"] for k in keys]
    lo = [hard[k]["ci_lo"] for k in keys]
    hi = [hard[k]["ci_hi"] for k in keys]
    yerr = np.vstack([np.array(means) - np.array(lo), np.array(hi) - np.array(means)])
    fig, ax = plt.subplots(figsize=(6.5, 3.4), constrained_layout=True)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=yerr, capsize=3, color="#3b7a57", ecolor="#222")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("ΔMSE (null/CF − factual)")
    ax.set_title("EEG instantaneous α — subject-bootstrap gates")
    fig.savefig(OUT / "fig2_eeg_cf_gates.png", dpi=200)
    plt.close(fig)


def fig3_alpha_r():
    curves_path = ROOT / "outputs/propagation_dynamics/eeg_instantaneous_harden_v1/seed_42/alpha_r_curves.json"
    curves = _load(curves_path)
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.4), constrained_layout=True)
    for c in curves[:40]:
        if c.get("r_centers") and c.get("alpha_mean"):
            ax.plot(c["r_centers"], c["alpha_mean"], color="#888", alpha=0.25, lw=0.8)
    # mean curve on common bins via interpolation
    xs = np.linspace(0.02, 0.18, 12)
    ys = []
    for c in curves:
        if len(c.get("r_centers", [])) < 2:
            continue
        ys.append(np.interp(xs, c["r_centers"], c["alpha_mean"]))
    if ys:
        arr = np.asarray(ys)
        ax.plot(xs, arr.mean(0), color="#c4543a", lw=2.2, label="mean")
        ax.fill_between(xs, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color="#c4543a", alpha=0.2)
    ax.set_xlabel("Inter-electrode distance (prior units)")
    ax.set_ylabel("α")
    ax.set_title("Distance-structured α(r)")
    ax.legend(frameon=False)
    fig.savefig(OUT / "fig3_alpha_vs_distance.png", dpi=200)
    plt.close(fig)


def fig4_replication_placeholder():
    lemon = _load(ROOT / "outputs/propagation_dynamics/eeg_lemon_replication_v1/summary_pooled.json")
    hard = _load(ROOT / "outputs/propagation_dynamics/eeg_instantaneous_harden_v1/summary_pooled.json")
    if not hard:
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    cohorts = ["ds004504"]
    rels = [hard["boot_rel_cf_geom"]["mean"]]
    los = [hard["boot_rel_cf_geom"]["ci_lo"]]
    his = [hard["boot_rel_cf_geom"]["ci_hi"]]
    if lemon:
        cohorts.append("LEMON")
        rels.append(lemon["boot_rel_cf_geom"]["mean"])
        los.append(lemon["boot_rel_cf_geom"]["ci_lo"])
        his.append(lemon["boot_rel_cf_geom"]["ci_hi"])
    x = np.arange(len(cohorts))
    yerr = np.vstack([np.array(rels) - np.array(los), np.array(his) - np.array(rels)])
    ax.bar(x, rels, yerr=yerr, capsize=4, color=["#2c6eaf", "#c4543a"][: len(cohorts)])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts)
    ax.set_ylabel("CF wrong-geom relative Δ")
    ax.set_title("Cross-cohort geometry binding")
    fig.savefig(OUT / "fig4_cross_cohort_cf_geom.png", dpi=200)
    plt.close(fig)


def main() -> None:
    fig1_regime_ranking()
    fig2_cf_gates()
    fig3_alpha_r()
    fig4_replication_placeholder()
    print(f"figures → {OUT}")
    for p in sorted(OUT.glob("fig*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
