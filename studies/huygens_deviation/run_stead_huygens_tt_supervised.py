# -*- coding: utf-8 -*-
"""TT-supervised α rescue with edge holdout (avoids circular full-graph corr).

Protocol:
  1. Per event, split undirected edges 50/50 into train/eval.
  2. Optimize α with L = L_pred + λ·L_tt(train edges only).
  3. Primary OOS claim: edge_tt_corr on **eval edges**.
  4. Null: shuffle residual targets on eval edges (permute upper-triangle pairing).
  5. Secondary: pred_mse vs waveform-shuffle null (must not collapse).

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_stead_huygens_tt_supervised.py \\
    --max-events 128 --steps 200 --tt-align 1.0 --tt-fit-mode mse \\
    --device cuda --output-dir outputs/huygens_deviation/tt_supervised_v7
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

from hnf.huygens_deviation.eval_phys import (
    edge_alpha_tt_alignment,
    forward_path_bias,
    make_edge_holdout_masks,
)
from hnf.huygens_deviation.event_invert import (
    EventAlphaInverter,
    EventInvertConfig,
    shuffle_waveforms_null,
)
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset
from hnf.huygens_deviation.visualize import save_alpha_npz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--max-stations", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--tt-align", type=float, default=1.0)
    p.add_argument("--tt-fit-mode", type=str, default="mse", choices=["mse", "corr"])
    p.add_argument("--holdout-frac", type=float, default=0.5)
    p.add_argument("--lag-mode", type=str, default="geometry", choices=["geometry", "pick_delta", "hybrid"])
    p.add_argument("--wave-speed", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--null-wave-repeats", type=int, default=1)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/tt_supervised_v7",
    )
    return p.parse_args()


def eval_edge_corr_null(
    alpha: torch.Tensor,
    dist: torch.Tensor,
    p: torch.Tensor,
    eval_mask: torch.Tensor,
    wave_speed: float,
    rng: np.random.Generator,
    n_rep: int = 20,
) -> float:
    """Shuffle P, recompute edge_tt on same eval mask; mean over reps."""
    vals = []
    for _ in range(n_rep):
        perm = rng.permutation(p.numel())
        p_n = p[torch.from_numpy(perm).to(p.device)]
        m = edge_alpha_tt_alignment(
            alpha, dist, p_n, wave_speed_km_s=wave_speed, edge_mask=eval_mask
        )
        if np.isfinite(m["edge_tt_corr"]):
            vals.append(m["edge_tt_corr"])
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "alpha").mkdir(parents=True, exist_ok=True)

    ds = STEADMultiStationEventDataset(
        args.split,
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        max_events=args.max_events,
        seed=args.seed,
    )
    print(
        f"[v7-tt] events={len(ds)} tt_fit={args.tt_fit_mode} λ={args.tt_align} "
        f"holdout={args.holdout_frac} lag={args.lag_mode} device={device}",
        flush=True,
    )
    if len(ds) == 0:
        raise SystemExit("No events")

    cfg = EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        tt_align=args.tt_align,
        tt_fit_mode=args.tt_fit_mode,
        wave_speed_km_s=args.wave_speed,
        lag_mode=args.lag_mode,
    )

    rows = []
    rng = np.random.default_rng(args.seed)
    for i in range(len(ds)):
        sample = ds[i]
        n = int(sample["n_stations"])
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dist_src = sample["dist_src_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]
        if not torch.isfinite(p).all():
            continue

        train_m, eval_m = make_edge_holdout_masks(
            n, holdout_frac=args.holdout_frac, seed=args.seed + i, device=device
        )
        inv = EventAlphaInverter(n, cfg).to(device)
        result = inv.invert_event(x, dist, dt, p, tt_edge_mask=train_m)
        alpha = result["alpha"]

        train_corr = edge_alpha_tt_alignment(
            alpha, dist, p, wave_speed_km_s=args.wave_speed, edge_mask=train_m
        )
        eval_corr = edge_alpha_tt_alignment(
            alpha, dist, p, wave_speed_km_s=args.wave_speed, edge_mask=eval_m
        )
        null_eval = eval_edge_corr_null(
            alpha, dist, p, eval_m, args.wave_speed, rng, n_rep=20
        )
        fwd = forward_path_bias(
            alpha.view(1, n, n, 1),
            dist_src.unsqueeze(0),
            torch.ones(1, n, dtype=torch.bool, device=device),
        )

        # Waveform null: re-invert with shuffled X (same TT train mask)
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + 1000 * i)
        x_n = shuffle_waveforms_null(x, gen=gen)
        inv_n = EventAlphaInverter(n, cfg).to(device)
        res_n = inv_n.invert_event(x_n, dist, dt, p, tt_edge_mask=train_m)

        row = {
            "source_id": sid,
            "n_stations": n,
            "pred_mse": result["pred_mse"],
            "pred_mse_null_wave": res_n["pred_mse"],
            "alpha_dev": result["alpha_dev"],
            "edge_tt_train": train_corr["edge_tt_corr"],
            "edge_tt_eval": eval_corr["edge_tt_corr"],
            "edge_tt_eval_null_p": null_eval,
            "forward_bias": fwd.get("forward_bias", float("nan")),
            "delta_eval_vs_null": (
                eval_corr["edge_tt_corr"] - null_eval
                if np.isfinite(eval_corr["edge_tt_corr"]) and np.isfinite(null_eval)
                else float("nan")
            ),
            "delta_pred_vs_null_wave": res_n["pred_mse"] - result["pred_mse"],
        }
        rows.append(row)
        save_alpha_npz(
            out_dir / "alpha" / f"{sid}.npz",
            alpha.cpu(),
            sid,
            meta={
                "dist_ij_km": dist.cpu().numpy(),
                "p_rel_sec": p.cpu().numpy(),
                "train_edge_mask": train_m.cpu().numpy(),
                "eval_edge_mask": eval_m.cpu().numpy(),
                "row": row,
            },
        )
        print(
            f"[v7-tt] {len(rows)}/{len(ds)} {sid} "
            f"mse={row['pred_mse']:.4f} (nullW={row['pred_mse_null_wave']:.4f}) "
            f"tt_tr={row['edge_tt_train']:.3f} tt_ev={row['edge_tt_eval']:.3f} "
            f"tt_null={row['edge_tt_eval_null_p']:.3f}",
            flush=True,
        )

    def mean_key(k: str) -> float:
        vals = [r[k] for r in rows if np.isfinite(r.get(k, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    # Bootstrap on paired deltas
    deltas_tt = [r["delta_eval_vs_null"] for r in rows if np.isfinite(r["delta_eval_vs_null"])]
    deltas_mse = [
        r["delta_pred_vs_null_wave"] for r in rows if np.isfinite(r["delta_pred_vs_null_wave"])
    ]
    boot_tt, boot_mse = [], []
    brng = np.random.default_rng(args.seed + 9)
    if deltas_tt:
        for _ in range(args.bootstrap):
            idx = brng.integers(0, len(deltas_tt), size=len(deltas_tt))
            boot_tt.append(float(np.mean([deltas_tt[j] for j in idx])))
    if deltas_mse:
        for _ in range(args.bootstrap):
            idx = brng.integers(0, len(deltas_mse), size=len(deltas_mse))
            boot_mse.append(float(np.mean([deltas_mse[j] for j in idx])))
    boot_tt = np.asarray(boot_tt) if boot_tt else np.array([float("nan")])
    boot_mse = np.asarray(boot_mse) if boot_mse else np.array([float("nan")])

    summary = {
        "n_events": len(rows),
        "tt_fit_mode": args.tt_fit_mode,
        "tt_align": args.tt_align,
        "holdout_frac": args.holdout_frac,
        "pred_mse_mean": mean_key("pred_mse"),
        "pred_mse_null_wave_mean": mean_key("pred_mse_null_wave"),
        "edge_tt_train_mean": mean_key("edge_tt_train"),
        "edge_tt_eval_mean": mean_key("edge_tt_eval"),
        "edge_tt_eval_null_p_mean": mean_key("edge_tt_eval_null_p"),
        "forward_bias_mean": mean_key("forward_bias"),
        "boot_delta_tt": {
            "mean": float(np.nanmean(boot_tt)),
            "ci_lo": float(np.nanquantile(boot_tt, 0.025)),
            "ci_hi": float(np.nanquantile(boot_tt, 0.975)),
            "p_gt0": float(np.nanmean(boot_tt > 0)),
        },
        "boot_delta_pred_improvement": {
            "mean": float(np.nanmean(boot_mse)),
            "ci_lo": float(np.nanquantile(boot_mse, 0.025)),
            "ci_hi": float(np.nanquantile(boot_mse, 0.975)),
            "p_gt0": float(np.nanmean(boot_mse > 0)),
        },
        "args": vars(args),
    }
    gates = {
        "eval_tt_gt_null_p": bool(
            summary["edge_tt_eval_mean"] > summary["edge_tt_eval_null_p_mean"]
        ),
        "boot_tt_ci_excludes_0": bool(summary["boot_delta_tt"]["ci_lo"] > 0),
        "pred_mse_lt_null_wave": bool(
            summary["pred_mse_mean"] < summary["pred_mse_null_wave_mean"]
        ),
        "boot_pred_improvement_ci_excludes_0": bool(
            summary["boot_delta_pred_improvement"]["ci_lo"] > 0
        ),
        "eval_tt_positive": bool(summary["edge_tt_eval_mean"] > 0.05),
    }
    summary["gates"] = gates

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "per_event.json").write_text(json.dumps(rows, indent=2))

    md = [
        "# TT-supervised α rescue (v7) — edge holdout OOS",
        "",
        f"- events: {len(rows)}, fit=`{args.tt_fit_mode}`, λ={args.tt_align}, holdout={args.holdout_frac}",
        f"- lag_mode=`{args.lag_mode}`, steps={args.steps}",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| edge_tt_corr **train** | {summary['edge_tt_train_mean']:.4f} |",
        f"| edge_tt_corr **eval (OOS)** | {summary['edge_tt_eval_mean']:.4f} |",
        f"| edge_tt_corr eval null (P-shuffle) | {summary['edge_tt_eval_null_p_mean']:.4f} |",
        f"| pred_mse | {summary['pred_mse_mean']:.4f} |",
        f"| pred_mse null_wave | {summary['pred_mse_null_wave_mean']:.4f} |",
        f"| forward_bias | {summary['forward_bias_mean']:.4f} |",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        "## Bootstrap",
        "",
        f"- Δ tt (eval−null): mean={summary['boot_delta_tt']['mean']:.4f} "
        f"CI=[{summary['boot_delta_tt']['ci_lo']:.4f}, {summary['boot_delta_tt']['ci_hi']:.4f}] "
        f"P(>0)={summary['boot_delta_tt']['p_gt0']:.3f}",
        f"- Δ pred (nullW−fact): mean={summary['boot_delta_pred_improvement']['mean']:.4f} "
        f"CI=[{summary['boot_delta_pred_improvement']['ci_lo']:.4f}, "
        f"{summary['boot_delta_pred_improvement']['ci_hi']:.4f}] "
        f"P(>0)={summary['boot_delta_pred_improvement']['p_gt0']:.3f}",
        "",
        "## Success rule",
        "",
        "- TT rescued only if eval_tt > 0.05, eval_tt > P-shuffle null, and bootstrap CI > 0.",
        "- Must also keep pred_mse better than waveform null (dynamics not destroyed).",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[v7-tt] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
