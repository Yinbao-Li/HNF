# -*- coding: utf-8 -*-
"""EEG Phase-2 v3 — paper-track Huygens gates (still no diffusion).

Adds to v2 (freeze_self):
  A) geometry scramble null: permute electrode positions → rebuild dist, keep x
  B) distance-structured α: α_ij = softplus(b0 + b1 r̂ + b2 r̂²) vs free edge α

Multi-seed aggregate for paper-facing CIs.

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_eeg_huygens_deviation_event_invert_v3.py \\
    --max-epochs 128 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/huygens_deviation/eeg_phase2_invert_v3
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

from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.event_invert import (
    DistanceAlphaInverter,
    EventAlphaInverter,
    EventInvertConfig,
    scramble_geometry_null,
    shuffle_waveforms_null,
)
from hnf.huygens_deviation.visualize import save_alpha_npz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-epochs", type=int, default=128)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--wave-speed", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--scalp-radius", type=float, default=0.1)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/eeg_phase2_invert_v3",
    )
    return p.parse_args()


def make_cfg(args: argparse.Namespace, *, ones: bool = False) -> EventInvertConfig:
    return EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=50.0 if ones else args.alpha_prior,
        tt_align=0.0,
        wave_speed_km_s=args.wave_speed,
        gamma=args.gamma,
        lag_mode="geometry",
        freeze_self=True,
        init_w_self=0.0,
        init_w_nb=1.0,
        init_logit=0.5413,
    )


def fit_ones(n, args, x, dist, dt, p, device) -> float:
    inv = EventAlphaInverter(n, make_cfg(args, ones=True)).to(device)
    with torch.no_grad():
        inv.logit_alpha.fill_(0.5413)
    inv.logit_alpha.requires_grad_(False)
    return float(inv.invert_event(x, dist, dt, p)["pred_mse"])


def boot(vals: list[float], seed: int, n_boot: int) -> dict:
    if not vals:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n_boot)]
    arr = np.asarray(boots)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_gt0": float((arr > 0).mean()),
    }


def run_seed(args: argparse.Namespace, seed: int, device: torch.device, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = EEGHuygensWindowDataset(
        data_dir=args.data_dir,
        split=args.split,
        max_epochs=args.max_epochs,
        epoch_sec=args.epoch_sec,
        seq_len=args.seq_len,
        scalp_radius=args.scalp_radius,
        seed=seed,
        synthetic_if_missing=True,
    )
    cfg = make_cfg(args)
    rows = []
    seed_dir = out_dir / f"seed_{seed}" / "alpha"
    seed_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eeg-p2-v3] seed={seed} epochs={len(ds)} device={device}", flush=True)

    for i in range(len(ds)):
        sample = ds[i]
        n = int(sample["n_stations"])
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]

        mse_ones = fit_ones(n, args, x, dist, dt, p, device)

        inv_f = EventAlphaInverter(n, cfg).to(device)
        fit_f = inv_f.invert_event(x, dist, dt, p)
        mse_f = float(fit_f["pred_mse"])
        a_dev_f = float(fit_f["alpha_dev"])

        gen_w = torch.Generator(device=device)
        gen_w.manual_seed(seed + 17 * i)
        x_w = shuffle_waveforms_null(x, gen=gen_w)
        mse_f_w = float(EventAlphaInverter(n, cfg).to(device).invert_event(x_w, dist, dt, p)["pred_mse"])

        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        dist_g = scramble_geometry_null(dist, gen=gen_g)
        mse_f_g = float(EventAlphaInverter(n, cfg).to(device).invert_event(x, dist_g, dt, p)["pred_mse"])

        inv_d = DistanceAlphaInverter(cfg).to(device)
        fit_d = inv_d.invert_event(x, dist, dt, p)
        mse_d = float(fit_d["pred_mse"])
        a_dev_d = float(fit_d["alpha_dev"])
        mse_d_w = float(DistanceAlphaInverter(cfg).to(device).invert_event(x_w, dist, dt, p)["pred_mse"])
        mse_d_g = float(DistanceAlphaInverter(cfg).to(device).invert_event(x, dist_g, dt, p)["pred_mse"])

        row = {
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "clinical_group": sample["clinical_group"],
            "seed": seed,
            "mse_ones": mse_ones,
            "mse_free": mse_f,
            "mse_free_null_wave": mse_f_w,
            "mse_free_null_geom": mse_f_g,
            "alpha_dev_free": a_dev_f,
            "mse_dist": mse_d,
            "mse_dist_null_wave": mse_d_w,
            "mse_dist_null_geom": mse_d_g,
            "alpha_dev_dist": a_dev_d,
            "delta_free_vs_ones": mse_ones - mse_f,
            "delta_free_vs_wave": mse_f_w - mse_f,
            "delta_free_vs_geom": mse_f_g - mse_f,
            "delta_dist_vs_ones": mse_ones - mse_d,
            "delta_dist_vs_wave": mse_d_w - mse_d,
            "delta_dist_vs_geom": mse_d_g - mse_d,
            "delta_free_vs_dist": mse_d - mse_f,
        }
        rows.append(row)
        save_alpha_npz(
            seed_dir / f"{sid}_free.npz",
            fit_f["alpha"].cpu(),
            sid,
            meta={"kind": np.asarray("free"), "alpha_dev": np.asarray(a_dev_f)},
        )
        save_alpha_npz(
            seed_dir / f"{sid}_dist.npz",
            fit_d["alpha"].cpu(),
            sid,
            meta={
                "kind": np.asarray("dist"),
                "alpha_dev": np.asarray(a_dev_d),
                "b0": np.asarray(fit_d["b0"]),
                "b1": np.asarray(fit_d["b1"]),
                "b2": np.asarray(fit_d["b2"]),
            },
        )
        print(
            f"[eeg-p2-v3] s{seed} {len(rows)}/{len(ds)} {sid} "
            f"free={mse_f:.4f} dist={mse_d:.4f} ones={mse_ones:.4f} "
            f"fW={mse_f_w:.4f} fG={mse_f_g:.4f}",
            flush=True,
        )

    def mean(k: str) -> float:
        return float(np.mean([r[k] for r in rows]))

    summary = {
        "seed": seed,
        "n_epochs": len(rows),
        "mse_ones": mean("mse_ones"),
        "mse_free": mean("mse_free"),
        "mse_free_null_wave": mean("mse_free_null_wave"),
        "mse_free_null_geom": mean("mse_free_null_geom"),
        "mse_dist": mean("mse_dist"),
        "mse_dist_null_wave": mean("mse_dist_null_wave"),
        "mse_dist_null_geom": mean("mse_dist_null_geom"),
        "alpha_dev_free": mean("alpha_dev_free"),
        "alpha_dev_dist": mean("alpha_dev_dist"),
        "boot_free_vs_ones": boot([r["delta_free_vs_ones"] for r in rows], seed + 1, args.bootstrap),
        "boot_free_vs_wave": boot([r["delta_free_vs_wave"] for r in rows], seed + 2, args.bootstrap),
        "boot_free_vs_geom": boot([r["delta_free_vs_geom"] for r in rows], seed + 3, args.bootstrap),
        "boot_dist_vs_ones": boot([r["delta_dist_vs_ones"] for r in rows], seed + 4, args.bootstrap),
        "boot_dist_vs_wave": boot([r["delta_dist_vs_wave"] for r in rows], seed + 5, args.bootstrap),
        "boot_dist_vs_geom": boot([r["delta_dist_vs_geom"] for r in rows], seed + 6, args.bootstrap),
    }

    def gate(mse_a: float, mse_b: float, boot_d: dict) -> bool:
        return bool(mse_a < mse_b and boot_d["ci_lo"] > 0)

    summary["gates"] = {
        "free_beats_ones": gate(summary["mse_free"], summary["mse_ones"], summary["boot_free_vs_ones"]),
        "free_beats_null_wave": gate(
            summary["mse_free"], summary["mse_free_null_wave"], summary["boot_free_vs_wave"]
        ),
        "free_beats_null_geom": gate(
            summary["mse_free"], summary["mse_free_null_geom"], summary["boot_free_vs_geom"]
        ),
        "dist_beats_ones": gate(summary["mse_dist"], summary["mse_ones"], summary["boot_dist_vs_ones"]),
        "dist_beats_null_wave": gate(
            summary["mse_dist"], summary["mse_dist_null_wave"], summary["boot_dist_vs_wave"]
        ),
        "dist_beats_null_geom": gate(
            summary["mse_dist"], summary["mse_dist_null_geom"], summary["boot_dist_vs_geom"]
        ),
        "alpha_dev_free_nontrivial": bool(summary["alpha_dev_free"] > 0.15),
        "alpha_dev_dist_nontrivial": bool(summary["alpha_dev_dist"] > 0.05),
    }
    (out_dir / f"seed_{seed}" / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"seed_{seed}" / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    per_seed = [run_seed(args, s, device, out_dir) for s in seeds]

    # Pool deltas across seeds for a single paper-facing table
    all_rows = []
    for s in seeds:
        all_rows.extend(json.loads((out_dir / f"seed_{s}" / "per_epoch.json").read_text()))

    pooled = {
        "seeds": seeds,
        "n_rows": len(all_rows),
        "mse_ones": float(np.mean([r["mse_ones"] for r in all_rows])),
        "mse_free": float(np.mean([r["mse_free"] for r in all_rows])),
        "mse_free_null_wave": float(np.mean([r["mse_free_null_wave"] for r in all_rows])),
        "mse_free_null_geom": float(np.mean([r["mse_free_null_geom"] for r in all_rows])),
        "mse_dist": float(np.mean([r["mse_dist"] for r in all_rows])),
        "mse_dist_null_wave": float(np.mean([r["mse_dist_null_wave"] for r in all_rows])),
        "mse_dist_null_geom": float(np.mean([r["mse_dist_null_geom"] for r in all_rows])),
        "boot_free_vs_ones": boot([r["delta_free_vs_ones"] for r in all_rows], 101, args.bootstrap),
        "boot_free_vs_wave": boot([r["delta_free_vs_wave"] for r in all_rows], 102, args.bootstrap),
        "boot_free_vs_geom": boot([r["delta_free_vs_geom"] for r in all_rows], 103, args.bootstrap),
        "boot_dist_vs_ones": boot([r["delta_dist_vs_ones"] for r in all_rows], 104, args.bootstrap),
        "boot_dist_vs_wave": boot([r["delta_dist_vs_wave"] for r in all_rows], 105, args.bootstrap),
        "boot_dist_vs_geom": boot([r["delta_dist_vs_geom"] for r in all_rows], 106, args.bootstrap),
        "per_seed_gates": {str(s["seed"]): s["gates"] for s in per_seed},
        "note": "Huygens-only; freeze_self; free vs distance-structured α; wave+geom nulls",
    }

    def g(mse_a, mse_b, b):
        return bool(mse_a < mse_b and b["ci_lo"] > 0)

    pooled["gates"] = {
        "free_beats_ones": g(pooled["mse_free"], pooled["mse_ones"], pooled["boot_free_vs_ones"]),
        "free_beats_null_wave": g(
            pooled["mse_free"], pooled["mse_free_null_wave"], pooled["boot_free_vs_wave"]
        ),
        "free_beats_null_geom": g(
            pooled["mse_free"], pooled["mse_free_null_geom"], pooled["boot_free_vs_geom"]
        ),
        "dist_beats_ones": g(pooled["mse_dist"], pooled["mse_ones"], pooled["boot_dist_vs_ones"]),
        "dist_beats_null_wave": g(
            pooled["mse_dist"], pooled["mse_dist_null_wave"], pooled["boot_dist_vs_wave"]
        ),
        "dist_beats_null_geom": g(
            pooled["mse_dist"], pooled["mse_dist_null_geom"], pooled["boot_dist_vs_geom"]
        ),
    }
    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))

    md = [
        "# EEG Phase-2 v3 — Huygens paper-track (geom null + distance α)",
        "",
        f"- seeds: {seeds}, rows={len(all_rows)}, freeze_self=1, **no diffusion**",
        "",
        "## Pooled MSE",
        "",
        "| model | factual | null_wave | null_geom | ones |",
        "|---|---:|---:|---:|---:|",
        f"| free α | {pooled['mse_free']:.4f} | {pooled['mse_free_null_wave']:.4f} | "
        f"{pooled['mse_free_null_geom']:.4f} | {pooled['mse_ones']:.4f} |",
        f"| distance α | {pooled['mse_dist']:.4f} | {pooled['mse_dist_null_wave']:.4f} | "
        f"{pooled['mse_dist_null_geom']:.4f} | {pooled['mse_ones']:.4f} |",
        "",
        "## Pooled gates",
        "",
    ]
    for k, v in pooled["gates"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        "## Bootstrap Δ (baseline − factual; >0 ⇒ factual better)",
        "",
        f"- free vs ones: {pooled['boot_free_vs_ones']}",
        f"- free vs wave: {pooled['boot_free_vs_wave']}",
        f"- free vs geom: {pooled['boot_free_vs_geom']}",
        f"- dist vs ones: {pooled['boot_dist_vs_ones']}",
        f"- dist vs wave: {pooled['boot_dist_vs_wave']}",
        f"- dist vs geom: {pooled['boot_dist_vs_geom']}",
        "",
        "## Per-seed gates",
        "",
        "```json",
        json.dumps(pooled["per_seed_gates"], indent=2),
        "```",
        "",
        "## Reading",
        "",
        "- free geom PASS + dist geom PASS ⇒ α gain is Huygens-geometry-bound (paper-grade path).",
        "- free geom PASS but dist FAIL ⇒ free edges help, but not as a distance field.",
        "- both geom FAIL ⇒ still not a propagation-deviation product under Huygens.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[eeg-p2-v3] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
