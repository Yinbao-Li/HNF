# -*- coding: utf-8 -*-
"""v5c: per-event α inversion; TT residual is held-out (tt_align=0 by default).

Null: shuffle waveforms vs fixed geometry (not joint relabeling).

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_stead_huygens_deviation_event_invert.py \\
    --max-events 64 --steps 200 --tt-align 0 --device cuda \\
    --output-dir outputs/huygens_deviation/event_invert_v5c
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
    path_consistency_score,
    travel_time_residual_corr,
)
from hnf.huygens_deviation.event_invert import (
    EventAlphaInverter,
    EventInvertConfig,
    shuffle_picks_null,
    shuffle_waveforms_null,
)
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset
from hnf.huygens_deviation.visualize import save_alpha_heatmap, save_alpha_npz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--max-events", type=int, default=64)
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--max-stations", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument(
        "--tt-align",
        type=float,
        default=0.0,
        help="In-loss TT alignment weight (0 = TT is held-out only; v5c default)",
    )
    p.add_argument("--wave-speed", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--null-repeats", type=int, default=1)
    p.add_argument(
        "--null-mode",
        type=str,
        default="waveforms",
        choices=["waveforms", "picks", "both"],
        help="waveforms: shuffle X vs fixed geometry; picks: shuffle P times; both: run both",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/event_invert_v5c",
    )
    p.add_argument("--bootstrap", type=int, default=0, help="Paired bootstrap resamples (0=off)")
    p.add_argument("--run-tag", type=str, default="v5c")
    p.add_argument(
        "--lag-mode",
        type=str,
        default="geometry",
        choices=["geometry", "pick_delta", "hybrid"],
        help="K_H delay: geometry d/c, or causal P-arrival delta (v6)",
    )
    return p.parse_args()


def metrics_for_alpha(
    alpha: torch.Tensor,
    dist_ij: torch.Tensor,
    dist_src: torch.Tensor,
    p_rel: torch.Tensor,
) -> dict[str, float]:
    n = alpha.size(0)
    a4 = alpha.view(1, n, n, 1)
    mask = torch.ones(1, n, dtype=torch.bool, device=alpha.device)
    out = {}
    out.update(forward_path_bias(a4, dist_src.unsqueeze(0), mask))
    out.update(
        travel_time_residual_corr(
            a4, dist_ij.unsqueeze(0), p_rel.unsqueeze(0), mask
        )
    )
    out.update(path_consistency_score(a4, dist_src.unsqueeze(0), p_rel.unsqueeze(0), mask))
    out.update(edge_alpha_tt_alignment(alpha, dist_ij, p_rel))
    out["alpha_dev"] = float((alpha - 1.0).abs().mean().cpu())
    out["alpha_mean"] = float(alpha.mean().cpu())
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "alpha").mkdir(parents=True, exist_ok=True)
    (out_dir / "fig").mkdir(parents=True, exist_ok=True)

    ds = STEADMultiStationEventDataset(
        args.split,
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        max_events=args.max_events,
        seed=args.seed,
    )
    print(
        f"[{args.run_tag}] events={len(ds)} split={args.split} null={args.null_mode} "
        f"tt_align={args.tt_align} lag_mode={args.lag_mode} device={device}",
        flush=True,
    )
    if len(ds) == 0:
        raise SystemExit("No events")

    cfg = EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        tt_align=args.tt_align,
        wave_speed_km_s=args.wave_speed,
        lag_mode=args.lag_mode,
    )

    rows = []
    null_rows = []
    for i in range(len(ds)):
        sample = ds[i]
        n = int(sample["n_stations"])
        x = sample["x"].to(device)
        dist_ij = sample["dist_ij_km"].to(device)
        dist_src = sample["dist_src_km"].to(device)
        p_rel = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]
        names = sample["station_names"]

        inv = EventAlphaInverter(n, cfg).to(device)
        result = inv.invert_event(x, dist_ij, dt, p_rel)
        alpha = result["alpha"]
        m = metrics_for_alpha(alpha, dist_ij, dist_src, p_rel)
        m.update(
            {
                "source_id": sid,
                "pred_mse": result["pred_mse"],
                "n_stations": n,
                "kind": "factual",
            }
        )
        rows.append(m)
        save_alpha_npz(
            out_dir / "alpha" / f"{sid}.npz",
            alpha.cpu(),
            sid,
            meta={
                "dist_ij_km": dist_ij.cpu().numpy(),
                "dist_src_km": dist_src.cpu().numpy(),
                "p_rel_sec": p_rel.cpu().numpy(),
                "station_names": names,
                "pred_mse": result["pred_mse"],
                "history": result["history"],
            },
        )
        if i < 12:
            save_alpha_heatmap(
                out_dir / "fig" / f"alpha_{sid}.png",
                alpha.cpu(),
                dist_ij.cpu(),
                names,
                sid,
            )

        # Valid nulls: break waveform↔geometry or pick↔geometry correspondence.
        null_modes = (
            ["waveforms", "picks"] if args.null_mode == "both" else [args.null_mode]
        )
        for nmode in null_modes:
            for r in range(args.null_repeats):
                gen = torch.Generator(device=device)
                gen.manual_seed(args.seed + 1000 * i + 17 * r + (0 if nmode == "waveforms" else 99))
                if nmode == "waveforms":
                    x_n = shuffle_waveforms_null(x, gen=gen)
                    dij_n, dsrc_n, p_n = dist_ij, dist_src, p_rel
                else:
                    x_n = x
                    dij_n, dsrc_n = dist_ij, dist_src
                    p_n = shuffle_picks_null(p_rel, gen=gen)
                inv_n = EventAlphaInverter(n, cfg).to(device)
                res_n = inv_n.invert_event(x_n, dij_n, dt, p_n)
                mn = metrics_for_alpha(res_n["alpha"], dij_n, dsrc_n, p_n)
                mn.update(
                    {
                        "source_id": sid,
                        "pred_mse": res_n["pred_mse"],
                        "n_stations": n,
                        "kind": f"null_{nmode}",
                        "null_rep": r,
                    }
                )
                null_rows.append(mn)

        print(
            f"[{args.run_tag}] {i+1}/{len(ds)} {sid} mse={result['pred_mse']:.4f} "
            f"a_dev={m['alpha_dev']:.3f} fwd={m.get('forward_bias', float('nan')):.3f} "
            f"tt={m.get('tt_resid_corr', float('nan')):.3f}",
            flush=True,
        )

    def agg(items: list[dict], prefix: str) -> dict[str, float]:
        keys = [
            "pred_mse",
            "alpha_dev",
            "forward_bias",
            "tt_resid_corr",
            "path_consistency",
            "edge_tt_corr",
        ]
        out = {}
        for k in keys:
            vals = [float(d[k]) for d in items if k in d and np.isfinite(d[k])]
            out[f"{prefix}_{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
            out[f"{prefix}_{k}_std"] = float(np.std(vals)) if vals else float("nan")
        return out

    null_wave = [r for r in null_rows if r.get("kind") == "null_waveforms"]
    null_pick = [r for r in null_rows if r.get("kind") == "null_picks"]
    # Backward-compat: if only one mode, also expose as "null_*"
    summary = {
        "n_events": len(rows),
        "n_null": len(null_rows),
        "null_mode": args.null_mode,
        **agg(rows, "fact"),
        **agg(null_wave if null_wave else null_rows, "null"),
        **agg(null_wave, "null_wave"),
        **agg(null_pick, "null_pick"),
        "args": vars(args),
    }

    def _gt(a: float, b: float) -> bool:
        return bool(np.isfinite(a) and np.isfinite(b) and a > b)

    gates = {
        "alpha_dev_gt_0.05": bool(summary["fact_alpha_dev_mean"] > 0.05),
        "forward_bias_gt_null_wave": _gt(
            summary["fact_forward_bias_mean"], summary.get("null_wave_forward_bias_mean", float("nan"))
        )
        if null_wave
        else _gt(summary["fact_forward_bias_mean"], summary["null_forward_bias_mean"]),
        "tt_resid_gt_null_wave": _gt(
            summary["fact_tt_resid_corr_mean"], summary.get("null_wave_tt_resid_corr_mean", float("nan"))
        )
        if null_wave
        else _gt(summary["fact_tt_resid_corr_mean"], summary["null_tt_resid_corr_mean"]),
        "pred_mse_lt_null_wave": _gt(
            summary.get("null_wave_pred_mse_mean", summary["null_pred_mse_mean"]),
            summary["fact_pred_mse_mean"],
        ),
    }
    if null_pick:
        gates["forward_bias_gt_null_pick"] = _gt(
            summary["fact_forward_bias_mean"], summary["null_pick_forward_bias_mean"]
        )
        gates["pred_mse_lt_null_pick"] = _gt(
            summary["null_pick_pred_mse_mean"], summary["fact_pred_mse_mean"]
        )
        gates["edge_tt_corr_gt_null_pick"] = _gt(
            summary.get("fact_edge_tt_corr_mean", float("nan")),
            summary.get("null_pick_edge_tt_corr_mean", float("nan")),
        )
    summary["gates"] = gates

    # Paired bootstrap: fact − null_wave on matched source_id
    bootstrap = {}
    if args.bootstrap > 0 and null_wave:
        fact_by = {r["source_id"]: r for r in rows}
        null_by = {}
        for r in null_wave:
            null_by.setdefault(r["source_id"], r)
        common = sorted(set(fact_by) & set(null_by))
        rng = np.random.default_rng(args.seed + 7)

        def _boot(metric: str, higher_better: bool = True) -> dict:
            deltas = []
            for _ in range(args.bootstrap):
                idx = rng.choice(len(common), size=len(common), replace=True)
                dvals = []
                for j in idx:
                    sid = common[j]
                    a = fact_by[sid].get(metric, float("nan"))
                    b = null_by[sid].get(metric, float("nan"))
                    if not (np.isfinite(a) and np.isfinite(b)):
                        continue
                    dvals.append(a - b if higher_better else b - a)
                if dvals:
                    deltas.append(float(np.mean(dvals)))
            if not deltas:
                return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
            arr = np.asarray(deltas)
            return {
                "mean": float(arr.mean()),
                "ci_lo": float(np.quantile(arr, 0.025)),
                "ci_hi": float(np.quantile(arr, 0.975)),
                "p_gt0": float((arr > 0).mean()),
            }

        bootstrap = {
            "delta_forward_bias": _boot("forward_bias", True),
            "delta_pred_mse_improvement": _boot("pred_mse", False),  # null - fact
            "delta_tt_resid_corr": _boot("tt_resid_corr", True),
        }
        summary["bootstrap"] = bootstrap
        for name, st in bootstrap.items():
            gates[f"boot_{name}_ci_excludes_0"] = bool(
                np.isfinite(st["ci_lo"]) and np.isfinite(st["ci_hi"]) and st["ci_lo"] > 0
            )
        summary["gates"] = gates

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "per_event.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "null_events.json").write_text(json.dumps(null_rows, indent=2))

    def _row(label: str, prefix: str) -> str:
        return (
            f"| {label} | {{{prefix}_pred_mse_mean:.4f}} | {{{prefix}_alpha_dev_mean:.3f}} | "
            f"{{{prefix}_forward_bias_mean:.3f}} | {{{prefix}_tt_resid_corr_mean:.3f}} |"
        ).format(**summary)

    md = [
        f"# STEAD Huygens Deviation — event-wise α inversion ({args.run_tag})",
        "",
        f"- events: {len(rows)} ({args.split})",
        f"- steps/event: {args.steps}, tt_align={args.tt_align} (0 ⇒ TT is OOS), "
        f"alpha_prior={args.alpha_prior}, lag_mode=`{args.lag_mode}`",
        f"- null_mode: `{args.null_mode}`, bootstrap={args.bootstrap}",
        "",
        "| set | pred_mse | alpha_dev | forward_bias | tt_resid_corr (OOS) |",
        "|---|---:|---:|---:|---:|",
        _row("factual", "fact"),
    ]
    if null_wave:
        md.append(_row("null_waveforms", "null_wave"))
    if null_pick:
        md.append(_row("null_picks", "null_pick"))
    if not null_wave and not null_pick:
        md.append(_row("null", "null"))
    md += ["", "## Gates", ""]
    for k, v in gates.items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    if bootstrap:
        md += ["", "## Bootstrap 95% CI (paired fact − null_wave)", ""]
        for mk, mv in bootstrap.items():
            md.append(
                f"- `{mk}`: mean={mv['mean']:.4f} CI=[{mv['ci_lo']:.4f}, {mv['ci_hi']:.4f}] "
                f"P(>0)={mv['p_gt0']:.3f}"
            )
    md += [
        "",
        "## Reading",
        "",
        "- Valid null breaks waveform↔geometry (or picks↔geometry), not joint relabeling.",
        "- Claim needs factual better than null on path metrics / lower pred MSE, with bootstrap support.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[{args.run_tag}] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
