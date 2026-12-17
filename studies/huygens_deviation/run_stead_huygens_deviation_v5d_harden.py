# -*- coding: utf-8 -*-
"""v5d hardening: more events, both nulls, bootstrap CIs, prior on/off.

Runs two panels (alpha_prior=0.01 and 0.0) via the event-invert tool and
writes a combined AGGREGATE with bootstrap deltas.

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_stead_huygens_deviation_v5d_harden.py \\
    --max-events 128 --steps 200 --bootstrap 500 --device cuda
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-root",
        type=str,
        default="outputs/huygens_deviation/event_invert_v5d",
    )
    return p.parse_args()


def run_panel(prior: float, out_dir: Path, args: argparse.Namespace) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "studies/huygens_deviation/run_stead_huygens_deviation_event_invert.py",
        "--split",
        args.split,
        "--max-events",
        str(args.max_events),
        "--steps",
        str(args.steps),
        "--null-mode",
        "both",
        "--null-repeats",
        "1",
        "--tt-align",
        "0",
        "--alpha-prior",
        str(prior),
        "--bootstrap",
        str(args.bootstrap),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--output-dir",
        str(out_dir),
        "--run-tag",
        "v5d",
    ]
    print("[v5d]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))
    return out_dir


def load_summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text())


def main() -> None:
    args = parse_args()
    root = ROOT / args.output_root
    root.mkdir(parents=True, exist_ok=True)

    panels = {
        "prior_0p01": run_panel(0.01, root / "prior_0p01", args),
        "prior_0": run_panel(0.0, root / "prior_0", args),
    }
    summaries = {k: load_summary(v) for k, v in panels.items()}

    lines = [
        "# STEAD Huygens Deviation — v5d hardening",
        "",
        f"- events: {args.max_events} ({args.split}), steps={args.steps}, bootstrap={args.bootstrap}",
        "- nulls: waveforms + picks; tt_align=0 (TT held-out)",
        "- panels: alpha_prior=0.01 vs 0.0",
        "",
    ]
    for name, s in summaries.items():
        lines += [
            f"## Panel `{name}`",
            "",
            f"- fact pred_mse={s.get('fact_pred_mse_mean', float('nan')):.4f} "
            f"fwd={s.get('fact_forward_bias_mean', float('nan')):.3f} "
            f"tt={s.get('fact_tt_resid_corr_mean', float('nan')):.3f}",
            f"- null_wave pred_mse={s.get('null_wave_pred_mse_mean', float('nan')):.4f} "
            f"fwd={s.get('null_wave_forward_bias_mean', float('nan')):.3f}",
            f"- null_pick pred_mse={s.get('null_pick_pred_mse_mean', float('nan')):.4f} "
            f"fwd={s.get('null_pick_forward_bias_mean', float('nan')):.3f}",
            "",
            "### Gates",
            "",
        ]
        for gk, gv in (s.get("gates") or {}).items():
            lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")
        boot = s.get("bootstrap") or {}
        if boot:
            lines += ["", "### Bootstrap 95% CI (fact − null_wave)", ""]
            for mk, mv in boot.items():
                if isinstance(mv, dict):
                    lines.append(
                        f"- `{mk}`: mean={mv.get('mean', float('nan')):.4f} "
                        f"CI=[{mv.get('ci_lo', float('nan')):.4f}, {mv.get('ci_hi', float('nan')):.4f}] "
                        f"P(>0)={mv.get('p_gt0', float('nan')):.3f}"
                    )
        lines.append("")

    # Cross-panel stability of forward bias
    fb_a = summaries["prior_0p01"].get("fact_forward_bias_mean", float("nan"))
    fb_b = summaries["prior_0"].get("fact_forward_bias_mean", float("nan"))
    lines += [
        "## Cross-prior stability",
        "",
        f"- forward_bias prior_0p01={fb_a:.3f}, prior_0={fb_b:.3f}",
        f"- same sign: **{'PASS' if np.isfinite(fb_a) and np.isfinite(fb_b) and (fb_a * fb_b > 0) else 'FAIL'}**",
        "",
        "## Verdict rule",
        "",
        "- Harden claim only if BOTH panels pass pred_mse_lt_null_wave + forward_bias_gt_null_wave,",
        "  bootstrap CI for Δfwd excludes 0 (or P(>0)≥0.95), and picks-null does not reverse the sign.",
        "",
    ]
    (root / "AGGREGATE.md").write_text("\n".join(lines))
    (root / "aggregate.json").write_text(json.dumps(summaries, indent=2))
    print((root / "AGGREGATE.md").read_text())
    print(f"[v5d] done → {root}", flush=True)


if __name__ == "__main__":
    main()
