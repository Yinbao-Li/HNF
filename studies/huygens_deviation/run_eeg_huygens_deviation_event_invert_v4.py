# -*- coding: utf-8 -*-
"""EEG Phase-2 v4 — strengthen Huygens claims (no diffusion).

Minimal upgrade package:
  1) distance-structured α as primary model
  2) shared LocalResponse fit once under α≡1, then frozen
  3) multi-step free-rollout loss (horizon>0)
  4) ≥5 seeds + subject-level bootstrap
  5) lag=0 ablation (same invert, lag_mode=zero)

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_eeg_huygens_deviation_event_invert_v4.py \\
    --max-epochs 128 --seeds 42,43,44,45,46 --horizon 5 --device cuda \\
    --output-dir outputs/huygens_deviation/eeg_phase2_invert_v4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.event_invert import (
    DistanceAlphaInverter,
    EventInvertConfig,
    fit_shared_response_alpha_one,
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
    p.add_argument("--shared-steps", type=int, default=400)
    p.add_argument("--shared-pool", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--wave-speed", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--scalp-radius", type=float, default=0.1)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--context-frac", type=float, default=0.5)
    p.add_argument("--next-step-weight", type=float, default=0.5)
    p.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/eeg_phase2_invert_v4",
    )
    return p.parse_args()


def make_cfg(args: argparse.Namespace, *, lag_mode: str = "geometry") -> EventInvertConfig:
    return EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        tt_align=0.0,
        wave_speed_km_s=args.wave_speed,
        gamma=args.gamma,
        lag_mode=lag_mode,
        freeze_self=True,
        init_w_self=0.0,
        init_w_nb=1.0,
        horizon=args.horizon,
        context_frac=args.context_frac,
        next_step_weight=args.next_step_weight,
        freeze_response=True,
    )


def subject_boot(rows: list[dict], key: str, seed: int, n_boot: int) -> dict:
    """Bootstrap over subjects: each draw = mean of subject-means of `key`."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get(key, float("nan"))):
            by[str(r["subject_id"])].append(float(r[key]))
    subjects = sorted(by.keys())
    if not subjects:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
    subj_mean = {s: float(np.mean(by[s])) for s in subjects}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        boots.append(float(np.mean([subj_mean[s] for s in chosen])))
    arr = np.asarray(boots)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_gt0": float((arr > 0).mean()),
        "n_subjects": len(subjects),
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
    pool_n = min(int(args.shared_pool), len(ds))
    pool = [ds[i] for i in range(pool_n)]
    print(f"[eeg-p2-v4] seed={seed} fit shared response on {pool_n} epochs…", flush=True)
    shared = fit_shared_response_alpha_one(pool, cfg, device, steps=args.shared_steps)
    resp_state = shared["state_dict"]
    print(f"[eeg-p2-v4] seed={seed} shared w_nb={shared['w_nb']:.4f}", flush=True)

    rows = []
    seed_dir = out_dir / f"seed_{seed}" / "alpha"
    seed_dir.mkdir(parents=True, exist_ok=True)

    def invert(dist_mode_lag: str, x, dist, dt, p) -> dict:
        c = make_cfg(args, lag_mode=dist_mode_lag)
        inv = DistanceAlphaInverter(c).to(device)
        inv.load_response({k: v.to(device) for k, v in resp_state.items()})
        return inv.invert_event(x, dist, dt, p)

    def ones_mse(x, dist, dt, p) -> float:
        # α≡1 with shared frozen response — evaluate only
        c = make_cfg(args)
        inv = DistanceAlphaInverter(c).to(device)
        inv.load_response({k: v.to(device) for k, v in resp_state.items()})
        with torch.no_grad():
            inv.b0.fill_(0.5413)
            inv.b1.fill_(0.0)
            inv.b2.fill_(0.0)
            # softplus(0.5413)≈1, b1=b2=0 ⇒ α≈1
            n = x.size(0) if x.ndim == 2 else x.size(1)
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            dij = dist
            a2d = inv.alpha_matrix(dij)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
            dist_b = dist.unsqueeze(0)
            dt_b = dt.view(1) if dt.ndim == 0 else dt
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            p_b = p.unsqueeze(0)
            return float(inv._pred_loss(xx, alpha, dist_b, dt_b, mask, p_b).cpu())

    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]

        fit = invert("geometry", x, dist, dt, p)
        mse = float(fit["pred_mse"])
        mse_1 = ones_mse(x, dist, dt, p)

        gen_w = torch.Generator(device=device)
        gen_w.manual_seed(seed + 17 * i)
        x_w = shuffle_waveforms_null(x, gen=gen_w)
        mse_w = float(invert("geometry", x_w, dist, dt, p)["pred_mse"])

        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        dist_g = scramble_geometry_null(dist, gen=gen_g)
        mse_g = float(invert("geometry", x, dist_g, dt, p)["pred_mse"])

        mse_lag0 = float(invert("zero", x, dist, dt, p)["pred_mse"])

        eps = 1e-6
        row = {
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "clinical_group": sample["clinical_group"],
            "seed": seed,
            "mse": mse,
            "mse_ones": mse_1,
            "mse_null_wave": mse_w,
            "mse_null_geom": mse_g,
            "mse_lag0": mse_lag0,
            "alpha_dev": float(fit["alpha_dev"]),
            "b0": float(fit["b0"]),
            "b1": float(fit["b1"]),
            "b2": float(fit["b2"]),
            "delta_vs_ones": mse_1 - mse,
            "delta_vs_wave": mse_w - mse,
            "delta_vs_geom": mse_g - mse,
            "delta_vs_lag0": mse_lag0 - mse,
            "rel_vs_ones": (mse_1 - mse) / max(mse, eps),
            "rel_vs_wave": (mse_w - mse) / max(mse, eps),
            "rel_vs_geom": (mse_g - mse) / max(mse, eps),
            "rel_vs_lag0": (mse_lag0 - mse) / max(mse, eps),
        }
        rows.append(row)
        save_alpha_npz(
            seed_dir / f"{sid}.npz",
            fit["alpha"].cpu(),
            sid,
            meta={
                "alpha_dev": np.asarray(fit["alpha_dev"]),
                "b0": np.asarray(fit["b0"]),
                "b1": np.asarray(fit["b1"]),
                "b2": np.asarray(fit["b2"]),
            },
        )
        print(
            f"[eeg-p2-v4] s{seed} {len(rows)}/{len(ds)} {sid} "
            f"mse={mse:.4f} ones={mse_1:.4f} W={mse_w:.4f} G={mse_g:.4f} L0={mse_lag0:.4f} "
            f"relG={row['rel_vs_geom']:.3f}",
            flush=True,
        )

    summary = {
        "seed": seed,
        "n_epochs": len(rows),
        "shared_w_nb": shared["w_nb"],
        "mse": float(np.mean([r["mse"] for r in rows])),
        "mse_ones": float(np.mean([r["mse_ones"] for r in rows])),
        "mse_null_wave": float(np.mean([r["mse_null_wave"] for r in rows])),
        "mse_null_geom": float(np.mean([r["mse_null_geom"] for r in rows])),
        "mse_lag0": float(np.mean([r["mse_lag0"] for r in rows])),
        "boot_subj_geom": subject_boot(rows, "delta_vs_geom", seed + 11, args.bootstrap),
        "boot_subj_wave": subject_boot(rows, "delta_vs_wave", seed + 12, args.bootstrap),
        "boot_subj_ones": subject_boot(rows, "delta_vs_ones", seed + 13, args.bootstrap),
        "boot_subj_lag0": subject_boot(rows, "delta_vs_lag0", seed + 14, args.bootstrap),
        "boot_subj_rel_geom": subject_boot(rows, "rel_vs_geom", seed + 15, args.bootstrap),
        "boot_subj_rel_lag0": subject_boot(rows, "rel_vs_lag0", seed + 16, args.bootstrap),
    }

    def gate(boot_d: dict) -> bool:
        return bool(np.isfinite(boot_d["ci_lo"]) and boot_d["ci_lo"] > 0)

    summary["gates"] = {
        "beats_ones": gate(summary["boot_subj_ones"]),
        "beats_null_wave": gate(summary["boot_subj_wave"]),
        "beats_null_geom": gate(summary["boot_subj_geom"]),
        "beats_lag0": gate(summary["boot_subj_lag0"]),
        "rel_geom_ci_pos": gate(summary["boot_subj_rel_geom"]),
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

    all_rows = []
    for s in seeds:
        all_rows.extend(json.loads((out_dir / f"seed_{s}" / "per_epoch.json").read_text()))

    pooled = {
        "seeds": seeds,
        "n_rows": len(all_rows),
        "horizon": args.horizon,
        "mse": float(np.mean([r["mse"] for r in all_rows])),
        "mse_ones": float(np.mean([r["mse_ones"] for r in all_rows])),
        "mse_null_wave": float(np.mean([r["mse_null_wave"] for r in all_rows])),
        "mse_null_geom": float(np.mean([r["mse_null_geom"] for r in all_rows])),
        "mse_lag0": float(np.mean([r["mse_lag0"] for r in all_rows])),
        "boot_subj_ones": subject_boot(all_rows, "delta_vs_ones", 201, args.bootstrap),
        "boot_subj_wave": subject_boot(all_rows, "delta_vs_wave", 202, args.bootstrap),
        "boot_subj_geom": subject_boot(all_rows, "delta_vs_geom", 203, args.bootstrap),
        "boot_subj_lag0": subject_boot(all_rows, "delta_vs_lag0", 204, args.bootstrap),
        "boot_subj_rel_geom": subject_boot(all_rows, "rel_vs_geom", 205, args.bootstrap),
        "boot_subj_rel_lag0": subject_boot(all_rows, "rel_vs_lag0", 206, args.bootstrap),
        "per_seed_gates": {str(s["seed"]): s["gates"] for s in per_seed},
    }

    def gate(b):
        return bool(np.isfinite(b["ci_lo"]) and b["ci_lo"] > 0)

    pooled["gates"] = {
        "beats_ones": gate(pooled["boot_subj_ones"]),
        "beats_null_wave": gate(pooled["boot_subj_wave"]),
        "beats_null_geom": gate(pooled["boot_subj_geom"]),
        "beats_lag0": gate(pooled["boot_subj_lag0"]),
        "rel_geom_ci_pos": gate(pooled["boot_subj_rel_geom"]),
    }
    # seed pass rate for geom
    geom_pass = [1 if per_seed[i]["gates"]["beats_null_geom"] else 0 for i in range(len(per_seed))]
    pooled["seed_pass_rate_geom"] = float(np.mean(geom_pass)) if geom_pass else float("nan")
    pooled["seed_pass_rate_lag0"] = float(
        np.mean([1 if s["gates"]["beats_lag0"] else 0 for s in per_seed])
    )

    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))
    md = [
        "# EEG Phase-2 v4 — strengthened Huygens (shared response, multi-step, subject boot)",
        "",
        f"- seeds={seeds}, rows={len(all_rows)}, horizon={args.horizon}, freeze_response=1, **no diffusion**",
        "",
        "| set | mse |",
        "|---|---:|",
        f"| distance α (fact) | {pooled['mse']:.4f} |",
        f"| α≡1 (shared resp) | {pooled['mse_ones']:.4f} |",
        f"| null channel-shuffle | {pooled['mse_null_wave']:.4f} |",
        f"| null geom-scramble | {pooled['mse_null_geom']:.4f} |",
        f"| lag=0 ablation | {pooled['mse_lag0']:.4f} |",
        "",
        "## Subject-level bootstrap gates",
        "",
    ]
    for k, v in pooled["gates"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        f"- seed_pass_rate_geom: {pooled['seed_pass_rate_geom']:.2f}",
        f"- seed_pass_rate_lag0: {pooled['seed_pass_rate_lag0']:.2f}",
        "",
        f"- boot Δ geom: {pooled['boot_subj_geom']}",
        f"- boot rel geom: {pooled['boot_subj_rel_geom']}",
        f"- boot Δ lag0: {pooled['boot_subj_lag0']}",
        f"- boot rel lag0: {pooled['boot_subj_rel_lag0']}",
        "",
        "## Per-seed gates",
        "",
        "```json",
        json.dumps(pooled["per_seed_gates"], indent=2),
        "```",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[eeg-p2-v4] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
