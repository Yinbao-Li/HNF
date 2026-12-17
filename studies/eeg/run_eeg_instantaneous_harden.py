# -*- coding: utf-8 -*-
"""Top-journal hardening for EEG instantaneous regime (Propagation Dynamics).

Pre-registered gates (subject-level bootstrap, ≥3 seeds):
  G1  distance-α beats α≡1
  G2  beats channel-shuffle null (refit)
  G3  beats geometry-scramble null (refit)
  G4  CF: factual α on scrambled geometry (no refit) worse than factual
  G5  CF: α≡1 on true geometry worse than factual α (no refit) — same as G1 eval path
  G6  CF: permute α edges (break distance structure) worse than factual (no refit)
  G7  (b1,b2) sign/stability across seeds (distance slope reproducible)

Also exports α(r) curve samples for figures.

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_instantaneous_harden.py \\
    --max-epochs 128 --seeds 42,43,44,45,46 --device cuda \\
    --output-dir outputs/propagation_dynamics/eeg_instantaneous_harden_v1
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
from hnf.huygens_deviation.event_invert import scramble_geometry_null, shuffle_waveforms_null
from hnf.huygens_deviation.visualize import save_alpha_npz
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-epochs", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=400)
    p.add_argument("--shared-pool", type=int, default=32)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/eeg_instantaneous_harden_v1",
    )
    return p.parse_args()


def cfg_from_args(args: argparse.Namespace) -> RegimeInvertConfig:
    return RegimeInvertConfig(
        steps=args.steps,
        lr=5e-2,
        alpha_prior=1e-2,
        freeze_self=True,
        freeze_response=True,
        horizon=args.horizon,
        context_frac=0.5,
        next_step_weight=0.5,
        gamma=2.0,
    )


def subject_boot(rows: list[dict], key: str, seed: int, n_boot: int) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get(key, float("nan"))):
            by[str(r["subject_id"])].append(float(r[key]))
    subjects = sorted(by.keys())
    if not subjects:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan"), "n_subjects": 0}
    sm = {s: float(np.mean(by[s])) for s in subjects}
    rng = np.random.default_rng(seed)
    boots = [
        float(np.mean([sm[s] for s in rng.choice(subjects, size=len(subjects), replace=True)]))
        for _ in range(n_boot)
    ]
    arr = np.asarray(boots)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_gt0": float((arr > 0).mean()),
        "n_subjects": len(subjects),
        "cohen_d_approx": float(arr.mean() / (arr.std() + 1e-12)),
    }


def permute_alpha_edges(alpha: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Break distance structure: shuffle off-diagonal entries, keep symmetry optional."""
    n = alpha.size(0)
    a = alpha.clone()
    eye = torch.eye(n, device=alpha.device, dtype=torch.bool)
    vals = a[~eye]
    perm = torch.randperm(vals.numel(), generator=gen, device=vals.device)
    out = a.clone()
    out[~eye] = vals[perm]
    out.fill_diagonal_(0.0)
    return out


def ones_alpha(n: int, device: torch.device) -> torch.Tensor:
    a = torch.ones(n, n, device=device)
    a.fill_diagonal_(0.0)
    return a


def alpha_vs_distance_curve(alpha: torch.Tensor, dist: torch.Tensor, n_bins: int = 8) -> dict:
    n = alpha.size(0)
    eye = torch.eye(n, device=alpha.device, dtype=torch.bool)
    d = dist[~eye].detach().cpu().numpy()
    a = alpha[~eye].detach().cpu().numpy()
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(d, qs)
    edges = np.unique(edges)
    centers, means = [], []
    for i in range(len(edges) - 1):
        m = (d >= edges[i]) & (d <= edges[i + 1] if i == len(edges) - 2 else d < edges[i + 1])
        if m.sum() < 3:
            continue
        centers.append(float(0.5 * (edges[i] + edges[i + 1])))
        means.append(float(a[m].mean()))
    return {"r_centers": centers, "alpha_mean": means}


def run_seed(args: argparse.Namespace, seed: int, device: torch.device, out_dir: Path) -> tuple[dict, list]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = EEGHuygensWindowDataset(
        data_dir=args.data_dir,
        split=args.split,
        max_epochs=args.max_epochs,
        epoch_sec=2.0,
        seq_len=80,
        seed=seed,
        synthetic_if_missing=True,
    )
    cfg = cfg_from_args(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    print(f"[harden] seed={seed} shared-fit instantaneous…", flush=True)
    shared = fit_shared_response(pool, "instantaneous", cfg, device, steps=args.shared_steps)
    resp = shared["state_dict"]

    rows = []
    curves = []
    alpha_dir = out_dir / f"seed_{seed}" / "alpha"
    alpha_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        n = int(sample["n_stations"])
        sid = sample["source_id"]

        inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        fit = inv.invert_event(x, dist, dt, p)
        alpha = fit["alpha"]
        mse = float(fit["pred_mse"])

        # G1 / G5: α≡1 eval (no refit) and ones with refit path via invert pinned
        mse_ones_cf = inv.eval_with_alpha(x, dist, dt, p, ones_alpha(n, device))

        gen_w = torch.Generator(device=device)
        gen_w.manual_seed(seed + 17 * i)
        x_w = shuffle_waveforms_null(x, gen=gen_w)
        inv_w = RegimeDistanceInverter("instantaneous", cfg).to(device)
        inv_w.load_response({k: v.to(device) for k, v in resp.items()})
        mse_w = float(inv_w.invert_event(x_w, dist, dt, p)["pred_mse"])

        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        dist_g = scramble_geometry_null(dist, gen=gen_g)
        inv_g = RegimeDistanceInverter("instantaneous", cfg).to(device)
        inv_g.load_response({k: v.to(device) for k, v in resp.items()})
        mse_g_refit = float(inv_g.invert_event(x, dist_g, dt, p)["pred_mse"])

        # G4: CF factual α on wrong geometry (no refit)
        mse_cf_geom = inv.eval_with_alpha(x, dist_g, dt, p, alpha)

        # G6: CF permute α
        gen_a = torch.Generator(device=device)
        gen_a.manual_seed(seed + 53 * i + 7)
        alpha_perm = permute_alpha_edges(alpha, gen_a)
        mse_cf_aperm = inv.eval_with_alpha(x, dist, dt, p, alpha_perm)

        eps = 1e-6
        row = {
            "seed": seed,
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "clinical_group": sample["clinical_group"],
            "mse": mse,
            "mse_ones_cf": mse_ones_cf,
            "mse_null_wave": mse_w,
            "mse_null_geom_refit": mse_g_refit,
            "mse_cf_wrong_geom": mse_cf_geom,
            "mse_cf_alpha_perm": mse_cf_aperm,
            "alpha_dev": float(fit["alpha_dev"]),
            "b0": float(fit["b0"]),
            "b1": float(fit["b1"]),
            "b2": float(fit["b2"]),
            "delta_vs_ones": mse_ones_cf - mse,
            "delta_vs_wave": mse_w - mse,
            "delta_vs_geom_refit": mse_g_refit - mse,
            "delta_cf_wrong_geom": mse_cf_geom - mse,
            "delta_cf_alpha_perm": mse_cf_aperm - mse,
            "rel_vs_ones": (mse_ones_cf - mse) / max(mse, eps),
            "rel_vs_geom_refit": (mse_g_refit - mse) / max(mse, eps),
            "rel_cf_wrong_geom": (mse_cf_geom - mse) / max(mse, eps),
            "rel_cf_alpha_perm": (mse_cf_aperm - mse) / max(mse, eps),
        }
        rows.append(row)
        curves.append({"source_id": sid, "seed": seed, **alpha_vs_distance_curve(alpha, dist)})
        save_alpha_npz(
            alpha_dir / f"{sid}.npz",
            alpha.cpu(),
            sid,
            meta={"b0": np.asarray(fit["b0"]), "b1": np.asarray(fit["b1"]), "b2": np.asarray(fit["b2"])},
        )
        print(
            f"[harden] s{seed} {len(rows)}/{len(ds)} {sid} mse={mse:.4f} "
            f"onesCF={mse_ones_cf:.4f} geomCF={mse_cf_geom:.4f} aPerm={mse_cf_aperm:.4f} "
            f"b1={fit['b1']:.3f}",
            flush=True,
        )

    def gate(b: dict) -> bool:
        return bool(np.isfinite(b["ci_lo"]) and b["ci_lo"] > 0)

    summary = {
        "seed": seed,
        "n": len(rows),
        "shared_w_nb": shared["w_nb"],
        "mse": float(np.mean([r["mse"] for r in rows])),
        "b1_mean": float(np.mean([r["b1"] for r in rows])),
        "b2_mean": float(np.mean([r["b2"] for r in rows])),
        "boot_ones": subject_boot(rows, "delta_vs_ones", seed + 1, args.bootstrap),
        "boot_wave": subject_boot(rows, "delta_vs_wave", seed + 2, args.bootstrap),
        "boot_geom_refit": subject_boot(rows, "delta_vs_geom_refit", seed + 3, args.bootstrap),
        "boot_cf_wrong_geom": subject_boot(rows, "delta_cf_wrong_geom", seed + 4, args.bootstrap),
        "boot_cf_alpha_perm": subject_boot(rows, "delta_cf_alpha_perm", seed + 5, args.bootstrap),
        "boot_rel_cf_geom": subject_boot(rows, "rel_cf_wrong_geom", seed + 6, args.bootstrap),
    }
    summary["gates"] = {
        "G1_beats_ones": gate(summary["boot_ones"]),
        "G2_beats_wave_null": gate(summary["boot_wave"]),
        "G3_beats_geom_refit": gate(summary["boot_geom_refit"]),
        "G4_cf_wrong_geom": gate(summary["boot_cf_wrong_geom"]),
        "G6_cf_alpha_perm": gate(summary["boot_cf_alpha_perm"]),
    }
    (out_dir / f"seed_{seed}" / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"seed_{seed}" / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    (out_dir / f"seed_{seed}" / "alpha_r_curves.json").write_text(json.dumps(curves, indent=2))
    return summary, rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    per_seed = []
    all_rows: list[dict] = []
    for seed in seeds:
        summary, rows = run_seed(args, seed, device, out_dir)
        per_seed.append(summary)
        all_rows.extend(rows)

    def gate(b):
        return bool(np.isfinite(b["ci_lo"]) and b["ci_lo"] > 0)

    pooled = {
        "prior": "instantaneous",
        "seeds": seeds,
        "n_rows": len(all_rows),
        "mse": float(np.mean([r["mse"] for r in all_rows])),
        "b1_mean": float(np.mean([r["b1"] for r in all_rows])),
        "b2_mean": float(np.mean([r["b2"] for r in all_rows])),
        "boot_ones": subject_boot(all_rows, "delta_vs_ones", 501, args.bootstrap),
        "boot_wave": subject_boot(all_rows, "delta_vs_wave", 502, args.bootstrap),
        "boot_geom_refit": subject_boot(all_rows, "delta_vs_geom_refit", 503, args.bootstrap),
        "boot_cf_wrong_geom": subject_boot(all_rows, "delta_cf_wrong_geom", 504, args.bootstrap),
        "boot_cf_alpha_perm": subject_boot(all_rows, "delta_cf_alpha_perm", 505, args.bootstrap),
        "boot_rel_ones": subject_boot(all_rows, "rel_vs_ones", 506, args.bootstrap),
        "boot_rel_cf_geom": subject_boot(all_rows, "rel_cf_wrong_geom", 507, args.bootstrap),
        "boot_rel_cf_aperm": subject_boot(all_rows, "rel_cf_alpha_perm", 508, args.bootstrap),
        "per_seed_gates": {str(s["seed"]): s["gates"] for s in per_seed},
    }
    pooled["gates"] = {
        "G1_beats_ones": gate(pooled["boot_ones"]),
        "G2_beats_wave_null": gate(pooled["boot_wave"]),
        "G3_beats_geom_refit": gate(pooled["boot_geom_refit"]),
        "G4_cf_wrong_geom": gate(pooled["boot_cf_wrong_geom"]),
        "G6_cf_alpha_perm": gate(pooled["boot_cf_alpha_perm"]),
    }
    # G7: fraction of seeds with mean b1 same sign as pooled
    b1_signs = [np.sign(s["b1_mean"]) for s in per_seed]
    pooled["G7_b1_sign_agreement"] = float(np.mean([s == np.sign(pooled["b1_mean"]) for s in b1_signs]))
    pooled["gates"]["G7_b1_stable"] = bool(pooled["G7_b1_sign_agreement"] >= 0.8)
    pooled["seed_pass_rate_G4"] = float(
        np.mean([1 if s["gates"]["G4_cf_wrong_geom"] else 0 for s in per_seed])
    )

    # Paper-level verdict
    must = ["G1_beats_ones", "G3_beats_geom_refit", "G4_cf_wrong_geom", "G6_cf_alpha_perm"]
    pooled["paper_ready_mechanism"] = all(pooled["gates"][k] for k in must)
    pooled["paper_ready_strong"] = bool(
        pooled["paper_ready_mechanism"]
        and pooled["gates"]["G2_beats_wave_null"]
        and pooled["gates"]["G7_b1_stable"]
        and pooled["boot_rel_cf_geom"]["mean"] >= 0.05
    )

    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))
    md = [
        "# EEG instantaneous hardening (paper-track)",
        "",
        f"- prior=`instantaneous`, seeds={seeds}, rows={len(all_rows)}, subject bootstrap",
        "",
        "| gate | result | effect (subject boot) |",
        "|---|---|---|",
        f"| G1 α vs α≡1 (CF) | {'PASS' if pooled['gates']['G1_beats_ones'] else 'FAIL'} | Δ={pooled['boot_ones']['mean']:.4f}, rel={pooled['boot_rel_ones']['mean']:.3f} |",
        f"| G2 channel-shuffle | {'PASS' if pooled['gates']['G2_beats_wave_null'] else 'FAIL'} | Δ={pooled['boot_wave']['mean']:.4f} |",
        f"| G3 geom-scramble refit | {'PASS' if pooled['gates']['G3_beats_geom_refit'] else 'FAIL'} | Δ={pooled['boot_geom_refit']['mean']:.4f} |",
        f"| G4 CF α on wrong geom | {'PASS' if pooled['gates']['G4_cf_wrong_geom'] else 'FAIL'} | Δ={pooled['boot_cf_wrong_geom']['mean']:.4f}, rel={pooled['boot_rel_cf_geom']['mean']:.3f} |",
        f"| G6 CF permute α | {'PASS' if pooled['gates']['G6_cf_alpha_perm'] else 'FAIL'} | Δ={pooled['boot_cf_alpha_perm']['mean']:.4f}, rel={pooled['boot_rel_cf_aperm']['mean']:.3f} |",
        f"| G7 b1 sign stability | {'PASS' if pooled['gates']['G7_b1_stable'] else 'FAIL'} | agree={pooled['G7_b1_sign_agreement']:.2f}, b1={pooled['b1_mean']:.3f} |",
        "",
        f"- **paper_ready_mechanism** (G1∧G3∧G4∧G6): **{'YES' if pooled['paper_ready_mechanism'] else 'NO'}**",
        f"- **paper_ready_strong** (+G2 +G7 +rel_cf_geom≥5%): **{'YES' if pooled['paper_ready_strong'] else 'NO'}**",
        "",
        "## Claim language (allowed if YES)",
        "",
        "- Mechanism: Under an instantaneous geometric prior, distance-structured α is "
        "geometry-bound and improves multi-electrode envelope prediction vs nulls/CFs.",
        "- Not allowed yet: universal Huygens law; clinical diagnosis from α alone.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[harden] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
