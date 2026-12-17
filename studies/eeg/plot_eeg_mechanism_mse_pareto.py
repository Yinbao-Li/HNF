# -*- coding: utf-8 -*-
"""Pareto figure: MSE vs CF-geometry mechanism score."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/propagation_dynamics/figures/propagation_dynamics"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    path = ROOT / "outputs/propagation_dynamics/eeg_baseline_cf_pareto_v1/summary_pooled.json"
    if not path.exists():
        print(f"missing {path}; run CF pareto first")
        return
    pooled = json.loads(path.read_text())
    models = pooled["models"]
    labels = {"ours": "inst+α (ours)", "fc": "FC |corr|", "free": "free adj", "local": "local AR"}
    colors = {"ours": "#c4543a", "fc": "#2c6eaf", "free": "#888", "local": "#555"}
    fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    for m, b in models.items():
        x = b["mse"]
        y = b["boot_rel_cf_geom"]["mean"]
        ylo, yhi = b["boot_rel_cf_geom"]["ci_lo"], b["boot_rel_cf_geom"]["ci_hi"]
        ax.errorbar(
            x,
            y,
            yerr=[[y - ylo], [yhi - y]],
            fmt="o",
            ms=9,
            color=colors.get(m, "k"),
            label=labels.get(m, m),
            capsize=3,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Probe MSE (lower = better forecast)")
    ax.set_ylabel("CF wrong-geometry relative Δ (higher = more geometry-bound)")
    ax.set_title("Mechanism–forecast Pareto")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "fig5_mechanism_mse_pareto.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'fig5_mechanism_mse_pareto.png'}")


if __name__ == "__main__":
    main()
