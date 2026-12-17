# -*- coding: utf-8 -*-
"""SST Phase-B H1c: named RDG closure under wider graph-diffusion support.

H1b (ℓ=0.05) failed C4: wrong RDG also within 5% of free — mass never sees mid/far r.
H1c: remine free-α RDG at ℓ=0.5 on a mine seed; freeze on held-out seeds.

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_sst_alpha_reinject_closure.py \\
    --length-scale 0.5 --mine-seed 42 --eval-seeds 43,44 \\
    --output-dir outputs/propagation_dynamics/sst_alpha_rdg_closure_v3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-windows", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=52)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=300)
    p.add_argument("--shared-pool", type=int, default=12)
    p.add_argument("--length-scale", type=float, default=0.5)
    p.add_argument("--mine-seed", type=int, default=42)
    p.add_argument("--eval-seeds", type=str, default="43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/sst_alpha_rdg_closure_v3",
    )
    return p.parse_args()


def rdg_alpha_matrix(dist: torch.Tensor, b0: float, b1: float, b2: float) -> torch.Tensor:
    n = dist.size(0)
    eye = torch.eye(n, device=dist.device, dtype=torch.bool)
    off = dist[~eye]
    mean = off.mean().clamp_min(1e-6)
    r = dist / mean
    a = F.softplus(
        torch.tensor(b0, device=dist.device, dtype=dist.dtype)
        + torch.tensor(b1, device=dist.device, dtype=dist.dtype) * r
        + torch.tensor(b2, device=dist.device, dtype=dist.dtype) * r * r
    )
    return a * (~eye).to(dtype=a.dtype)


def subject_boot(rows: list[dict], key: str, seed: int, n_boot: int) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get(key, float("nan"))):
            by[str(r["subject_id"])].append(float(r[key]))
    subjects = sorted(by.keys())
    if not subjects:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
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
    }


def make_cfg(args: argparse.Namespace) -> RegimeInvertConfig:
    return RegimeInvertConfig(
        steps=args.steps,
        lr=5e-2,
        alpha_prior=1e-2,
        freeze_self=True,
        freeze_response=True,
        horizon=5,
        context_frac=0.5,
        next_step_weight=0.5,
        gamma=2.0,
        wave_speed=2.0,
        diffusivity=0.05,
        diff_time=1.0,
        length_scale=float(args.length_scale),
        wave_lag_mode="geometry",
    )


def _shared_and_ds(args, seed, device):
    ds = SSTSensorWindowDataset(
        split=args.split,
        seq_len=args.seq_len,
        stride=args.stride,
        max_windows=args.max_windows,
        seed=seed,
    )
    cfg = make_cfg(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    shared = fit_shared_response(pool, "graph_diffusion", cfg, device, steps=args.shared_steps)
    return ds, cfg, shared["state_dict"]


def mine_online(args: argparse.Namespace, device: torch.device) -> dict:
    """Fit free α on mine-seed windows; return mean (b0,b1,b2) + sign stats."""
    seed = int(args.mine_seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"[rdg-h1c] mining on seed={seed} ℓ={args.length_scale}…", flush=True)
    ds, cfg, resp = _shared_and_ds(args, seed, device)
    b0s, b1s, b2s = [], [], []
    for i in range(len(ds)):
        sample = ds[i]
        inv = RegimeDistanceInverter("graph_diffusion", cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        fit = inv.invert_event(
            sample["x"].to(device),
            sample["dist_ij_km"].to(device),
            sample["dt_sec"].to(device),
            sample["p_rel_sec"].to(device),
        )
        b0s.append(float(fit["b0"]))
        b1s.append(float(fit["b1"]))
        b2s.append(float(fit["b2"]))
        if (i + 1) % 8 == 0 or i + 1 == len(ds):
            print(
                f"[rdg-h1c] mine {i+1}/{len(ds)} b0={b0s[-1]:.3f} b1={b1s[-1]:.3f} b2={b2s[-1]:.3f}",
                flush=True,
            )
    b0 = float(np.mean(b0s))
    b1 = float(np.mean(b1s))
    b2 = float(np.mean(b2s))
    return {
        "mine_seed": seed,
        "length_scale": float(args.length_scale),
        "n": len(b0s),
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "b1_sign_pos": float((np.asarray(b1s) > 0).mean()),
        "b2_sign_neg": float((np.asarray(b2s) < 0).mean()),
        "b1_std": float(np.std(b1s)),
        "b2_std": float(np.std(b2s)),
        "reinject_mode": "named_frozen_alpha_wide_ell",
        "hypothesis": (
            f"At ℓ={args.length_scale}, stable RDG g=softplus(b0+b1 r̂+b2 r̂²) is a named "
            "frozen α that explains free-α on held-out seeds; wrong RDG does not."
        ),
    }


def eval_seed(
    args: argparse.Namespace,
    *,
    mined: dict,
    seed: int,
    device: torch.device,
) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"[rdg-h1c] eval seed={seed}…", flush=True)
    ds, cfg, resp = _shared_and_ds(args, seed, device)
    b0, b1, b2 = mined["b0"], mined["b1"], mined["b2"]
    rows = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        inv = RegimeDistanceInverter("graph_diffusion", cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})

        with torch.no_grad():
            inv.b0.fill_(0.5413)
            inv.b1.zero_()
            inv.b2.zero_()
        mse_ones = float(inv.eval_with_alpha(x, dist, dt, p, inv.alpha_matrix(dist)))
        mse_named = float(inv.eval_with_alpha(x, dist, dt, p, rdg_alpha_matrix(dist, b0, b1, b2)))
        mse_wrong = float(inv.eval_with_alpha(x, dist, dt, p, rdg_alpha_matrix(dist, b0, -b1, -b2)))
        fit = inv.invert_event(x, dist, dt, p)
        mse_free = float(fit["pred_mse"])

        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 31 * i + 7)
        inv_g = RegimeDistanceInverter("graph_diffusion", cfg).to(device)
        inv_g.load_response({k: v.to(device) for k, v in resp.items()})
        fit_g = inv_g.invert_event(x, scramble_geometry_null(dist, gen=gen), dt, p)

        rows.append(
            {
                "seed": seed,
                "source_id": sample["source_id"],
                "subject_id": sample["subject_id"],
                "mse_free": mse_free,
                "mse_ones": mse_ones,
                "mse_named": mse_named,
                "mse_wrong": mse_wrong,
                "delta_geom_free": float(fit_g["pred_mse"]) - mse_free,
                "delta_ones_minus_named": mse_ones - mse_named,
                "delta_wrong_minus_named": mse_wrong - mse_named,
                "rel_named_vs_free": (mse_named - mse_free) / max(mse_free, 1e-6),
                "rel_wrong_vs_free": (mse_wrong - mse_free) / max(mse_free, 1e-6),
                "b1_free": float(fit["b1"]),
                "b2_free": float(fit["b2"]),
            }
        )
        if (i + 1) % 8 == 0 or i + 1 == len(ds):
            print(
                f"[rdg-h1c] s{seed} {i+1}/{len(ds)} "
                f"free={mse_free:.4f} named={mse_named:.4f} ones={mse_ones:.4f} wrong={mse_wrong:.4f}",
                flush=True,
            )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_seeds = [int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()]

    mined = mine_online(args, device)
    (out_dir / "hypothesis_mine.json").write_text(json.dumps(mined, indent=2))
    print(
        f"[rdg-h1c] mined b0={mined['b0']:.4f} b1={mined['b1']:.4f} b2={mined['b2']:.4f} "
        f"sign+b1={mined['b1_sign_pos']:.2f} sign-b2={mined['b2_sign_neg']:.2f}",
        flush=True,
    )

    all_rows: list[dict] = []
    for seed in eval_seeds:
        all_rows.extend(eval_seed(args, mined=mined, seed=seed, device=device))

    block = {
        "n": len(all_rows),
        "length_scale": float(args.length_scale),
        "mse_free": float(np.mean([r["mse_free"] for r in all_rows])),
        "mse_ones": float(np.mean([r["mse_ones"] for r in all_rows])),
        "mse_named": float(np.mean([r["mse_named"] for r in all_rows])),
        "mse_wrong": float(np.mean([r["mse_wrong"] for r in all_rows])),
        "boot_named_beats_ones": subject_boot(all_rows, "delta_ones_minus_named", 21, args.bootstrap),
        "boot_wrong_worse_named": subject_boot(all_rows, "delta_wrong_minus_named", 22, args.bootstrap),
        "boot_geom_free": subject_boot(all_rows, "delta_geom_free", 23, args.bootstrap),
        "mean_rel_named_vs_free": float(np.mean([r["rel_named_vs_free"] for r in all_rows])),
        "mean_rel_wrong_vs_free": float(np.mean([r["rel_wrong_vs_free"] for r in all_rows])),
    }

    b1_agree = max(mined["b1_sign_pos"], 1.0 - mined["b1_sign_pos"])
    b2_agree = max(mined["b2_sign_neg"], 1.0 - mined["b2_sign_neg"])
    gates = {
        "C1_named_within_5pct_of_free": bool(block["mean_rel_named_vs_free"] <= 0.05),
        "C2_named_beats_ones": bool(block["boot_named_beats_ones"]["ci_lo"] > 0),
        "C3_free_geom_bound": bool(block["boot_geom_free"]["ci_lo"] > 0),
        # C4: wrong clearly fails — both >5% vs free AND worse than named (CI)
        "C4_wrong_fails_C1": bool(block["mean_rel_wrong_vs_free"] > 0.05),
        "C4b_wrong_worse_than_named": bool(block["boot_wrong_worse_named"]["ci_lo"] > 0),
        "B2_stability_mine": bool(b1_agree >= 0.9 and b2_agree >= 0.9),
        "B2_b1_sign_agreement": float(b1_agree),
        "B2_b2_sign_agreement": float(b2_agree),
    }
    closure_pass = all(
        gates[k]
        for k in (
            "C1_named_within_5pct_of_free",
            "C2_named_beats_ones",
            "C3_free_geom_bound",
            "C4_wrong_fails_C1",
            "C4b_wrong_worse_than_named",
            "B2_stability_mine",
        )
    )

    payload = {
        "version": "h1c_wide_ell_named_alpha",
        "hypothesis": mined,
        "block": block,
        "gates": gates,
        "closure_pass": closure_pass,
    }
    (out_dir / "summary_pooled.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "rows.json").write_text(json.dumps(all_rows, indent=2))

    md = [
        "# SST α RDG closure (Phase B / H1c — wide ℓ + named frozen α)",
        "",
        mined["hypothesis"],
        "",
        f"- mine seed={mined['mine_seed']}, eval seeds={eval_seeds}, ℓ={args.length_scale}",
        f"- mined: b0={mined['b0']:.4f}, b1={mined['b1']:.4f}, b2={mined['b2']:.4f} "
        f"(sign+b1={mined['b1_sign_pos']:.2f}, sign−b2={mined['b2_sign_neg']:.2f})",
        f"- n={block['n']}",
        "",
        "| probe | mse |",
        "|---|---:|",
        f"| free α (fit) | {block['mse_free']:.4f} |",
        f"| named RDG (frozen) | {block['mse_named']:.4f} |",
        f"| α≡1 | {block['mse_ones']:.4f} |",
        f"| wrong RDG (−b1,−b2) | {block['mse_wrong']:.4f} |",
        "",
        f"- rel (named−free)/free = {block['mean_rel_named_vs_free']:.4f} (need ≤0.05)",
        f"- rel (wrong−free)/free = {block['mean_rel_wrong_vs_free']:.4f} (need >0.05)",
        f"- named≻ones CI_lo={block['boot_named_beats_ones']['ci_lo']:.4f}",
        f"- wrong≻named CI_lo={block['boot_wrong_worse_named']['ci_lo']:.4f}",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        f"- **closure_pass**: **{'YES' if closure_pass else 'NO'}**",
        "",
        "H1b (ℓ=0.05) failed C4; H1c widens prior support so RDG shape is identifiable.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[rdg-h1c] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
