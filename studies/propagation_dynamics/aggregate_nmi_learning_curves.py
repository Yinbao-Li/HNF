#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate NMI learning-curve results into one board."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/nmi_track/learning_curves")
    p.add_argument("--output", default="outputs/nmi_track/learning_curves/AGGREGATE.json")
    p.add_argument(
        "--pnf-mode",
        choices=("default", "adaptive", "both"),
        default="both",
        help="Which PNF eval block to score (default thresholds vs adaptive_strategy).",
    )
    return p.parse_args()


def _resolve(root: Path, job_dir: Path) -> Path:
    if job_dir.is_absolute():
        return job_dir
    cand = root / job_dir
    if cand.exists():
        return cand
    # MATRIX stores paths like outputs/nmi_track/learning_curves/...
    repo = root
    for _ in range(4):
        if (repo / job_dir).exists():
            return repo / job_dir
        repo = repo.parent
    return root.parent.parent / job_dir if (root.parent.parent / job_dir).exists() else job_dir


def load_metrics(job_dir: Path, model: str) -> dict | None:
    if model == "pnf":
        for name in ("eval.json", "analysis.json", "test_metrics.json"):
            p = job_dir / name
            if p.exists():
                return json.loads(p.read_text())
        return None
    p = job_dir / "test_metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _from_block(block: dict | None) -> dict:
    if not isinstance(block, dict):
        return {}
    out = {}
    det = block.get("det") if isinstance(block.get("det"), dict) else {}
    p = block.get("p") if isinstance(block.get("p"), dict) else {}
    s = block.get("s") if isinstance(block.get("s"), dict) else {}
    if det:
        out["det_f1"] = det.get("f1")
    if p:
        out["p_f1"] = p.get("f1")
        out["p_mae"] = p.get("mae_sec")
    if s:
        out["s_f1"] = s.get("f1")
        out["s_mae"] = s.get("mae_sec")
    # adaptive_strategy stores mae at top level
    if out.get("p_mae") is None:
        out["p_mae"] = block.get("p_mae_sec") or block.get("p_mae")
    if out.get("s_mae") is None:
        out["s_mae"] = block.get("s_mae_sec") or block.get("s_mae")
    return {k: v for k, v in out.items() if v is not None}


def extract_scores(model: str, m: dict, pnf_mode: str = "default") -> dict:
    if model != "pnf":
        return {
            "p_f1": m.get("p_f1"),
            "s_f1": m.get("s_f1"),
            "det_f1": m.get("det_f1"),
            "p_mae": m.get("p_mae_sec") or m.get("p_mae"),
            "s_mae": m.get("s_mae_sec") or m.get("s_mae"),
            "score_source": "test_metrics",
        }

    # Prefer nested blocks from analyze_stead_picking
    default = _from_block(m.get("default"))
    adaptive = _from_block(m.get("adaptive_strategy") or m.get("adaptive"))
    # top-level MAE often pairs with default picks
    if default and default.get("p_mae") is None and "p_mae_sec" in m:
        default["p_mae"] = m.get("p_mae_sec")
    if default and default.get("s_mae") is None and "s_mae_sec" in m:
        default["s_mae"] = m.get("s_mae_sec")

    if pnf_mode == "adaptive" and adaptive:
        out = dict(adaptive)
        out["score_source"] = "adaptive_strategy"
        return out
    if pnf_mode == "default" and default:
        out = dict(default)
        out["score_source"] = "default"
        return out
    if pnf_mode == "both":
        # Primary columns = default (fair vs SeisBench fixed thresholds);
        # also attach adaptive_* for readability board.
        out = dict(default) if default else dict(adaptive)
        out["score_source"] = "default" if default else "adaptive_strategy"
        if adaptive:
            out["adaptive_p_f1"] = adaptive.get("p_f1")
            out["adaptive_s_f1"] = adaptive.get("s_f1")
            out["adaptive_det_f1"] = adaptive.get("det_f1")
        return out

    # flat fallback
    out = {}
    for k in ("p_f1", "s_f1", "det_f1", "p_mae", "s_mae"):
        if k in m:
            out[k] = m[k]
    out["score_source"] = "flat"
    return out


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    matrix = json.loads((root / "MATRIX.json").read_text())
    rows = []
    for job in matrix["jobs"]:
        # Skip excluded n=10000 empty stubs if no ckpt
        d = _resolve(root, Path(job["dir"]))
        m = load_metrics(d, job["model"])
        row = {
            "seed": job["seed"],
            "n_event": job["n_event"],
            "model": job["model"],
            "dir": str(d),
            "has_ckpt": (d / "best.pt").exists(),
            "has_metrics": m is not None,
        }
        if m:
            scores = extract_scores(job["model"], m, pnf_mode=args.pnf_mode)
            row.update(scores)
            row["raw_keys"] = sorted(m.keys())[:20]
        rows.append(row)
    df = pd.DataFrame(rows)
    # Focus board on n in completed grid (drop empty 10k stubs without metrics)
    df_board = df[df["has_metrics"] | (df["n_event"] != 10000)].copy()
    df.to_csv(root / "aggregate_rows.csv", index=False)

    score_cols = [c for c in ("p_f1", "s_f1", "det_f1", "p_mae", "s_mae") if c in df.columns]
    summary = {
        "n_jobs": int(len(df)),
        "n_with_metrics": int(df["has_metrics"].sum()),
        "pnf_mode": args.pnf_mode,
        "by_n_model": [],
    }
    mean = pd.DataFrame()
    if score_cols:
        usable = df[df["has_metrics"]].copy()
        mean = usable.groupby(["n_event", "model"])[score_cols].mean().reset_index()
        std = usable.groupby(["n_event", "model"])[score_cols].std().reset_index()
        cnt = usable.groupby(["n_event", "model"])[score_cols[0]].count().reset_index(name="n_seeds")
        mean.to_csv(root / "aggregate_mean.csv", index=False)
        std.to_csv(root / "aggregate_std.csv", index=False)
        summary["table_csv"] = str(root / "aggregate_mean.csv")
        summary["by_n_model"] = mean.to_dict(orient="records")
        summary["n_seeds"] = cnt.to_dict(orient="records")

    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# NMI learning-curve aggregate",
        "",
        f"jobs with metrics: {summary['n_with_metrics']}/{summary['n_jobs']}",
        f"PNF score block: `{args.pnf_mode}` (primary columns use fixed default thresholds for fair SeisBench compare).",
        "",
        "| n | model | det F1 | P F1 | S F1 | P MAE | S MAE |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary.get("by_n_model", []):
        def fmt(k: str) -> str:
            v = r.get(k)
            return f"{float(v):.3f}" if v is not None and v == v else "NA"

        lines.append(
            f"| {r['n_event']} | `{r['model']}` | {fmt('det_f1')} | {fmt('p_f1')} | "
            f"{fmt('s_f1')} | {fmt('p_mae')} | {fmt('s_mae')} |"
        )

    # Adaptive PNF side board if present
    if "adaptive_p_f1" in df.columns and df["adaptive_p_f1"].notna().any():
        lines += [
            "",
            "## PNF adaptive_strategy (secondary; not used for black-box compare)",
            "",
            "| n | adaptive P F1 | adaptive S F1 |",
            "|---:|---:|---:|",
        ]
        sub = df[(df["model"] == "pnf") & df["adaptive_p_f1"].notna()]
        g = sub.groupby("n_event")[["adaptive_p_f1", "adaptive_s_f1"]].mean().reset_index()
        for _, r in g.iterrows():
            lines.append(
                f"| {int(r['n_event'])} | {r['adaptive_p_f1']:.3f} | {r['adaptive_s_f1']:.3f} |"
            )

    missing = df[~df["has_metrics"] & (df["n_event"] != 10000)]
    if len(missing):
        lines += ["", "## Missing metrics", ""]
        for _, r in missing.iterrows():
            lines.append(f"- seed{r['seed']}/n{r['n_event']}/{r['model']} ckpt={r['has_ckpt']}")

    (root / "AGGREGATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
