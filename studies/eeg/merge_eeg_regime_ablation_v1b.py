# -*- coding: utf-8 -*-
"""Merge v1 stable priors (diffusion/graph_diffusion) with v1b re-run (instantaneous/wave)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studies.eeg.run_eeg_propagation_regime_ablation import subject_boot  # type: ignore


def load_rows(base: Path, prior: str) -> list[dict]:
    rows = []
    for seed_dir in sorted((base / prior).glob("seed_*")):
        p = seed_dir / "per_epoch.json"
        if p.exists():
            rows.extend(json.loads(p.read_text()))
    return rows


def main() -> None:
    v1 = ROOT / "outputs/propagation_dynamics/eeg_regime_ablation_v1"
    v1b = ROOT / "outputs/propagation_dynamics/eeg_regime_ablation_v1b"
    out = ROOT / "outputs/propagation_dynamics/eeg_regime_ablation_merged"
    out.mkdir(parents=True, exist_ok=True)

    blocks = []
    for prior, base in [
        ("graph_diffusion", v1),
        ("diffusion", v1),
        ("instantaneous", v1b),
        ("wave", v1b),
    ]:
        sub = load_rows(base, prior)
        if not sub:
            print(f"missing rows for {prior} under {base}")
            continue
        # drop non-finite mse
        sub = [r for r in sub if np.isfinite(r.get("mse", float("nan"))) and r["mse"] < 1e6]
        if not sub:
            print(f"all rows invalid for {prior}")
            continue
        block = {
            "prior": prior,
            "source": str(base.name),
            "n": len(sub),
            "mse": float(np.mean([r["mse"] for r in sub])),
            "mse_ones": float(np.mean([r["mse_ones"] for r in sub])),
            "mean_lag": float(np.mean([r["mean_lag"] for r in sub])),
            "boot_geom": subject_boot(sub, "delta_vs_geom", 401, 500),
            "boot_rel_geom": subject_boot(sub, "rel_vs_geom", 402, 500),
            "boot_ones": subject_boot(sub, "delta_vs_ones", 403, 500),
            "alpha_dev": float(np.mean([r["alpha_dev"] for r in sub])),
        }
        block["gates"] = {
            "beats_ones": bool(block["boot_ones"]["ci_lo"] > 0),
            "beats_null_geom": bool(block["boot_geom"]["ci_lo"] > 0),
        }
        blocks.append(block)

    ranking = sorted(
        blocks,
        key=lambda b: (int(b["gates"]["beats_null_geom"]), b["boot_rel_geom"]["mean"], -b["mse"]),
        reverse=True,
    )
    (out / "summary_pooled.json").write_text(json.dumps({"ranking": ranking}, indent=2))
    md = [
        "# EEG regime ablation — merged (v1 stable + v1b repaired)",
        "",
        "Fixes: column-normalized instantaneous/wave amp; rollout clamp; w_nb clamp.",
        "",
        "| rank | prior | source | mse | mean_lag | rel_geom | geom | ones |",
        "|---:|---|---|---:|---:|---:|---|---|",
    ]
    for i, b in enumerate(ranking, 1):
        md.append(
            f"| {i} | `{b['prior']}` | {b['source']} | {b['mse']:.4f} | {b['mean_lag']:.2f} | "
            f"{b['boot_rel_geom']['mean']:.4f} | "
            f"{'PASS' if b['gates']['beats_null_geom'] else 'FAIL'} | "
            f"{'PASS' if b['gates']['beats_ones'] else 'FAIL'} |"
        )
    md += ["", f"**Preferred:** `{ranking[0]['prior']}`" if ranking else "", ""]
    (out / "AGGREGATE.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
