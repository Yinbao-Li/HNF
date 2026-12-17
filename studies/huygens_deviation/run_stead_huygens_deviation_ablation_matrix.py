# -*- coding: utf-8 -*-
"""Run STEAD Huygens-deviation ablations and write AGGREGATE.md.

Modes: fixed_kh | learnable_kernel | huygens_alpha
Also runs a second seed for huygens_alpha to estimate α stability.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def run_one(mode: str, out_dir: Path, seed: int, args: argparse.Namespace) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "studies/huygens_deviation/train_stead_huygens_deviation.py",
        "--mode",
        mode,
        "--max-events",
        str(args.max_events),
        "--max-val-events",
        str(args.max_val_events),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--seq-len",
        str(args.seq_len),
        "--min-stations",
        str(args.min_stations),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--output-dir",
        str(out_dir),
        "--alpha-mode",
        "static" if mode == "huygens_alpha" else "ones",
        "--residual-scale",
        str(args.residual_scale),
        "--save-every",
        str(max(1, args.epochs // 2)),
    ]
    print("[ABL] ", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))
    return out_dir


def load_best_val(run_dir: Path) -> dict:
    hist = json.loads((run_dir / "history.json").read_text())
    if not hist:
        return {}
    # Prefer last epoch row that has val_pred_mse
    best = min(hist, key=lambda r: r.get("val_pred_mse", float("inf")))
    return best


def alpha_seed_cosine(dir_a: Path, dir_b: Path) -> float:
    a_files = {p.name: p for p in (dir_a / "alpha").glob("*.npz")}
    b_files = {p.name: p for p in (dir_b / "alpha").glob("*.npz")}
    common = sorted(set(a_files) & set(b_files))
    if not common:
        return float("nan")
    sims = []
    for name in common:
        aa = np.load(a_files[name], allow_pickle=True)["alpha"]
        bb = np.load(b_files[name], allow_pickle=True)["alpha"]
        # mean over time if 3D
        if aa.ndim == 3:
            aa = aa.mean(axis=-1)
        if bb.ndim == 3:
            bb = bb.mean(axis=-1)
        n = min(aa.shape[0], bb.shape[0])
        va = aa[:n, :n].reshape(-1)
        vb = bb[:n, :n].reshape(-1)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-8
        sims.append(float(np.dot(va, vb) / denom))
    return float(np.mean(sims)) if sims else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--max-val-events", type=int, default=32)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--residual-scale", type=float, default=1.0)
    p.add_argument(
        "--output-root",
        type=str,
        default="outputs/huygens_deviation/ablation_matrix_v4",
    )
    args = p.parse_args()
    root = ROOT / args.output_root
    root.mkdir(parents=True, exist_ok=True)

    modes = ["fixed_kh", "learnable_kernel", "huygens_alpha"]
    rows = []
    for mode in modes:
        run_dir = root / f"{mode}_seed42"
        run_one(mode, run_dir, seed=42, args=args)
        row = {"mode": mode, "seed": 42, **load_best_val(run_dir)}
        rows.append(row)
        (run_dir / "summary.json").write_text(json.dumps(row, indent=2))

    # Second seed for α stability
    run_a = root / "huygens_alpha_seed42"
    run_b = root / "huygens_alpha_seed7"
    run_one("huygens_alpha", run_b, seed=7, args=args)
    cos = alpha_seed_cosine(run_a, run_b)
    rows.append({"mode": "huygens_alpha", "seed": 7, **load_best_val(run_b)})

    lines = [
        "# STEAD Huygens Deviation — ablation matrix v4 (static softplus α)",
        "",
        f"- events train/val caps: {args.max_events}/{args.max_val_events}",
        f"- epochs: {args.epochs}, seq_len: {args.seq_len}, device: {args.device}",
        f"- α mode for huygens_alpha: **static softplus** (no residual clamp)",
        f"- α seed cosine (huygens_alpha 42 vs 7): **{cos:.4f}**",
        "",
        "| mode | seed | val_mse | forward_bias | tt_resid_corr | cf_drop_frac | alpha_dev |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {mode} | {seed} | {mse:.5f} | {fb:.3f} | {tt:.3f} | {cf:.2f} | {ad:.3f} |".format(
                mode=r.get("mode"),
                seed=r.get("seed"),
                mse=r.get("val_mse", r.get("val_pred_mse", float("nan"))),
                fb=r.get("val_forward_bias", float("nan")),
                tt=r.get("val_tt_resid_corr", float("nan")),
                cf=r.get("val_cf_energy_drop_frac", float("nan")),
                ad=r.get("val_alpha_dev_mean", float("nan")),
            )
        )
    ha = [r for r in rows if r.get("mode") == "huygens_alpha" and r.get("seed") == 42]
    fk = [r for r in rows if r.get("mode") == "fixed_kh"]
    gates = []
    if ha and fk:
        ad = ha[0].get("val_alpha_dev_mean", 0.0) or 0.0
        fb = ha[0].get("val_forward_bias", 0.0) or 0.0
        mse_ha = ha[0].get("val_pred_mse", float("nan"))
        mse_fk = fk[0].get("val_pred_mse", float("nan"))
        gates.append(f"- alpha_dev > 0.05: {'PASS' if ad > 0.05 else 'FAIL'} ({ad:.4f})")
        gates.append(f"- forward_bias > 0.02: {'PASS' if fb > 0.02 else 'FAIL'} ({fb:.4f})")
        gates.append(
            f"- α seed cosine > 0.7: {'PASS' if cos > 0.7 else 'FAIL'} ({cos:.4f})"
        )
        if np.isfinite(mse_ha) and np.isfinite(mse_fk):
            gates.append(
                f"- val_mse ≤ fixed_kh + 5%: "
                f"{'PASS' if mse_ha <= mse_fk * 1.05 else 'FAIL'} "
                f"(ha={mse_ha:.4f}, fk={mse_fk:.4f})"
            )
    lines += [
        "",
        "## Success gates (v4)",
        "",
        *gates,
        "",
        "## Reading guide",
        "",
        "- v4: free static softplus α (can leave 1 substantially).",
        "- If alpha_dev large but forward_bias/tt_resid still fail → α is fitting noise, not path physics.",
        "",
    ]
    (root / "AGGREGATE.md").write_text("\n".join(lines))
    (root / "aggregate.json").write_text(
        json.dumps({"rows": rows, "alpha_seed_cosine": cos}, indent=2)
    )
    print((root / "AGGREGATE.md").read_text())
    print(f"[ABL] done → {root}", flush=True)


if __name__ == "__main__":
    main()
