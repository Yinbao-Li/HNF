# -*- coding: utf-8 -*-
"""Post-hoc picks-aware edge metric on saved α (no re-inversion).

Primary test: corr(|α-1|, |Δp - d/c|) on factual P times vs shuffled-P null
(same α). This isolates whether α edge structure aligns with true residuals.

Example:
  PYTHONPATH=. python studies/huygens_deviation/eval_stead_huygens_edge_tt_metric.py \\
    --alpha-dir outputs/huygens_deviation/event_invert_v6/alpha \\
    --output outputs/huygens_deviation/event_invert_v6/edge_tt_metric.md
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

from hnf.huygens_deviation.eval_phys import edge_alpha_tt_alignment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--alpha-dir",
        type=str,
        default="outputs/huygens_deviation/event_invert_v6/alpha",
    )
    p.add_argument("--wave-speed", type=float, default=6.0)
    p.add_argument("--null-repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output",
        type=str,
        default="outputs/huygens_deviation/event_invert_v6/edge_tt_metric.md",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    alpha_dir = Path(args.alpha_dir)
    files = sorted(alpha_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No α files in {alpha_dir}")

    rng = np.random.default_rng(args.seed)
    fact_corrs = []
    null_corrs = []
    per_event = []

    for fp in files:
        z = np.load(fp, allow_pickle=True)
        alpha = torch.from_numpy(np.asarray(z["alpha"], dtype=np.float32))
        if alpha.ndim == 3:
            alpha = alpha.mean(dim=-1)
        dist = torch.from_numpy(np.asarray(z["dist_ij_km"], dtype=np.float32))
        p = torch.from_numpy(np.asarray(z["p_rel_sec"], dtype=np.float32))
        if not torch.isfinite(p).all():
            continue
        fact = edge_alpha_tt_alignment(
            alpha, dist, p, wave_speed_km_s=args.wave_speed
        )
        if not np.isfinite(fact["edge_tt_corr"]):
            continue
        fact_corrs.append(fact["edge_tt_corr"])

        null_vals = []
        for r in range(args.null_repeats):
            perm = rng.permutation(p.numel())
            p_n = p[perm]
            nul = edge_alpha_tt_alignment(
                alpha, dist, p_n, wave_speed_km_s=args.wave_speed
            )
            if np.isfinite(nul["edge_tt_corr"]):
                null_vals.append(nul["edge_tt_corr"])
        null_mean = float(np.mean(null_vals)) if null_vals else float("nan")
        null_corrs.append(null_mean)
        per_event.append(
            {
                "source_id": str(z["source_id"]) if "source_id" in z.files else fp.stem,
                "edge_tt_corr_fact": fact["edge_tt_corr"],
                "edge_tt_corr_null_p_shuf": null_mean,
                "edge_tt_n": fact["edge_tt_n"],
                "delta": fact["edge_tt_corr"] - null_mean
                if np.isfinite(null_mean)
                else float("nan"),
            }
        )

    fact_m = float(np.mean(fact_corrs)) if fact_corrs else float("nan")
    null_m = float(np.mean(null_corrs)) if null_corrs else float("nan")
    deltas = [e["delta"] for e in per_event if np.isfinite(e["delta"])]
    # paired bootstrap
    boot = []
    if deltas:
        for _ in range(500):
            idx = rng.integers(0, len(deltas), size=len(deltas))
            boot.append(float(np.mean([deltas[i] for i in idx])))
    boot = np.asarray(boot) if boot else np.asarray([float("nan")])

    summary = {
        "n_events": len(per_event),
        "fact_edge_tt_corr_mean": fact_m,
        "null_p_shuf_edge_tt_corr_mean": null_m,
        "delta_mean": float(np.mean(deltas)) if deltas else float("nan"),
        "boot_ci_lo": float(np.quantile(boot, 0.025)),
        "boot_ci_hi": float(np.quantile(boot, 0.975)),
        "boot_p_gt0": float((boot > 0).mean()) if boot.size else float("nan"),
        "gate_fact_gt_null": bool(fact_m > null_m),
        "gate_boot_ci_excludes_0": bool(
            np.isfinite(boot).all() and float(np.quantile(boot, 0.025)) > 0
        ),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "edge_tt_metric.json").write_text(
        json.dumps({"summary": summary, "per_event": per_event}, indent=2)
    )
    md = [
        "# Edge-level α–travel-time residual alignment (post-hoc)",
        "",
        f"- α dir: `{alpha_dir}`",
        f"- events used: {summary['n_events']}",
        f"- null: shuffle P times, **same α** ({args.null_repeats} reps / event)",
        "",
        "| set | edge_tt_corr mean |",
        "|---|---:|",
        f"| factual P | {fact_m:.4f} |",
        f"| shuffled P null | {null_m:.4f} |",
        f"| Δ (fact − null) | {summary['delta_mean']:.4f} |",
        "",
        "## Gates",
        "",
        f"- fact > null: **{'PASS' if summary['gate_fact_gt_null'] else 'FAIL'}**",
        f"- bootstrap Δ CI excludes 0: **{'PASS' if summary['gate_boot_ci_excludes_0'] else 'FAIL'}** "
        f"(CI=[{summary['boot_ci_lo']:.4f}, {summary['boot_ci_hi']:.4f}], "
        f"P(>0)={summary['boot_p_gt0']:.3f})",
        "",
        "## Reading",
        "",
        "- This metric is picks-aware (unlike `forward_bias`).",
        "- PASS ⇒ |α−1| is larger on edges with larger |Δp − d/c| than under shuffled picks.",
        "",
    ]
    out.write_text("\n".join(md))
    print(out.read_text())
    print(f"[edge-tt] done → {out}", flush=True)


if __name__ == "__main__":
    main()
