# -*- coding: utf-8 -*-
"""SST: Propagation-Dynamics prior ablation (third domain; expect diffusion).

Same α class / response / budget as EEG — only K_prior changes:
  wave | instantaneous | diffusion | graph_diffusion

Success for Domain-III packaging: preferred regime is diffusion or graph_diffusion
(not wave; not a copy of EEG instantaneous).

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_sst_propagation_regime_ablation.py \\
    --max-windows 64 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/propagation_dynamics/sst_regime_ablation_v1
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

from hnf.huygens_deviation.event_invert import scramble_geometry_null, shuffle_waveforms_null
from hnf.huygens_deviation.visualize import save_alpha_npz
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset

PRIORS = ("diffusion", "graph_diffusion", "instantaneous", "wave")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-windows", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=52)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=400)
    p.add_argument("--shared-pool", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--priors", type=str, default=",".join(PRIORS))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/sst_regime_ablation_v1",
    )
    return p.parse_args()


def make_cfg(args: argparse.Namespace) -> RegimeInvertConfig:
    # Matched budget with EEG ablation (do not retune per prior).
    return RegimeInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        freeze_self=True,
        freeze_response=True,
        horizon=args.horizon,
        context_frac=0.5,
        next_step_weight=0.5,
        gamma=2.0,
        wave_speed=2.0,
        diffusivity=0.05,
        diff_time=1.0,
        length_scale=0.05,
        wave_lag_mode="geometry",
    )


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


def run_prior_seed(
    args: argparse.Namespace,
    prior: str,
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> tuple[dict, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = SSTSensorWindowDataset(
        split=args.split,
        seq_len=args.seq_len,
        stride=args.stride,
        max_windows=args.max_windows,
        seed=seed,
    )
    cfg = make_cfg(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    print(f"[sst-regime] prior={prior} seed={seed} n={len(ds)} shared-fit…", flush=True)
    shared = fit_shared_response(pool, prior, cfg, device, steps=args.shared_steps)
    resp = shared["state_dict"]

    rows = []
    alpha_dir = out_dir / prior / f"seed_{seed}" / "alpha"
    alpha_dir.mkdir(parents=True, exist_ok=True)

    def invert(x, dist, dt, p):
        inv = RegimeDistanceInverter(prior, cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        return inv.invert_event(x, dist, dt, p)

    def ones_mse(x, dist, dt, p):
        inv = RegimeDistanceInverter(prior, cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        with torch.no_grad():
            inv.b0.fill_(0.5413)
            inv.b1.zero_()
            inv.b2.zero_()
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            n = xx.size(1)
            a2d = inv.alpha_matrix(dist)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            return float(
                inv._pred_loss(
                    xx,
                    alpha,
                    dist.unsqueeze(0),
                    dt.view(1) if dt.ndim == 0 else dt,
                    mask,
                    p.unsqueeze(0),
                ).cpu()
            )

    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]
        fit = invert(x, dist, dt, p)
        mse = float(fit["pred_mse"])
        mse_1 = ones_mse(x, dist, dt, p)
        gen_w = torch.Generator(device=device)
        gen_w.manual_seed(seed + 17 * i)
        mse_w = float(invert(shuffle_waveforms_null(x, gen=gen_w), dist, dt, p)["pred_mse"])
        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        mse_g = float(invert(x, scramble_geometry_null(dist, gen=gen_g), dt, p)["pred_mse"])
        eps = 1e-6
        row = {
            "prior": prior,
            "seed": seed,
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "mse": mse,
            "mse_ones": mse_1,
            "mse_null_wave": mse_w,
            "mse_null_geom": mse_g,
            "alpha_dev": float(fit["alpha_dev"]),
            "b1": float(fit["b1"]),
            "b2": float(fit["b2"]),
            "delta_vs_ones": mse_1 - mse,
            "delta_vs_wave": mse_w - mse,
            "delta_vs_geom": mse_g - mse,
            "rel_vs_geom": (mse_g - mse) / max(mse, eps),
            "mean_lag": float(fit["prior_lag"].float().mean().cpu()),
        }
        rows.append(row)
        save_alpha_npz(
            alpha_dir / f"{sid}.npz",
            fit["alpha"].cpu(),
            sid,
            meta={
                "prior": np.asarray(prior),
                "prior_amp": fit["prior_amp"][0].cpu().numpy()
                if fit["prior_amp"].ndim == 3
                else fit["prior_amp"].cpu().numpy(),
                "prior_lag": fit["prior_lag"][0].cpu().numpy()
                if fit["prior_lag"].ndim == 3
                else fit["prior_lag"].cpu().numpy(),
            },
        )
        print(
            f"[sst-regime] {prior} s{seed} {len(rows)}/{len(ds)} {sid} "
            f"mse={mse:.4f} ones={mse_1:.4f} G={mse_g:.4f} relG={row['rel_vs_geom']:.3f}",
            flush=True,
        )

    summary = {
        "prior": prior,
        "seed": seed,
        "n": len(rows),
        "mse": float(np.mean([r["mse"] for r in rows])),
        "mse_ones": float(np.mean([r["mse_ones"] for r in rows])),
        "mse_null_geom": float(np.mean([r["mse_null_geom"] for r in rows])),
        "mean_lag": float(np.mean([r["mean_lag"] for r in rows])),
        "boot_geom": subject_boot(rows, "delta_vs_geom", seed + 3, args.bootstrap),
        "boot_rel_geom": subject_boot(rows, "rel_vs_geom", seed + 4, args.bootstrap),
        "boot_ones": subject_boot(rows, "delta_vs_ones", seed + 5, args.bootstrap),
        "boot_wave": subject_boot(rows, "delta_vs_wave", seed + 6, args.bootstrap),
    }
    summary["gates"] = {
        "beats_ones": bool(summary["boot_ones"]["ci_lo"] > 0),
        "beats_null_wave": bool(summary["boot_wave"]["ci_lo"] > 0),
        "beats_null_geom": bool(summary["boot_geom"]["ci_lo"] > 0),
    }
    (out_dir / prior / f"seed_{seed}" / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / prior / f"seed_{seed}" / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    return summary, rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    priors = [s.strip() for s in args.priors.split(",") if s.strip()]

    all_rows: list[dict] = []
    per = []
    for prior in priors:
        for seed in seeds:
            summary, rows = run_prior_seed(args, prior, seed, device, out_dir)
            per.append(summary)
            all_rows.extend(rows)

    ranking = []
    for prior in priors:
        sub = [r for r in all_rows if r["prior"] == prior]
        if not sub:
            continue
        block = {
            "prior": prior,
            "mse": float(np.mean([r["mse"] for r in sub])),
            "mse_ones": float(np.mean([r["mse_ones"] for r in sub])),
            "mean_lag": float(np.mean([r["mean_lag"] for r in sub])),
            "boot_geom": subject_boot(sub, "delta_vs_geom", 301, args.bootstrap),
            "boot_rel_geom": subject_boot(sub, "rel_vs_geom", 302, args.bootstrap),
            "boot_ones": subject_boot(sub, "delta_vs_ones", 303, args.bootstrap),
            "boot_wave": subject_boot(sub, "delta_vs_wave", 304, args.bootstrap),
            "alpha_dev": float(np.mean([r["alpha_dev"] for r in sub])),
        }
        block["gates"] = {
            "beats_ones": bool(block["boot_ones"]["ci_lo"] > 0),
            "beats_null_wave": bool(block["boot_wave"]["ci_lo"] > 0),
            "beats_null_geom": bool(block["boot_geom"]["ci_lo"] > 0),
        }
        block["score_rel_geom"] = block["boot_rel_geom"]["mean"]
        ranking.append(block)

    ranking_sorted = sorted(
        ranking,
        key=lambda b: (
            int(b["gates"]["beats_null_geom"]),
            b["boot_rel_geom"]["mean"],
            -b["mse"],
        ),
        reverse=True,
    )
    preferred = ranking_sorted[0]["prior"] if ranking_sorted else "n/a"
    diffusion_family = preferred in {"diffusion", "graph_diffusion"}
    payload = {
        "framework": "propagation_dynamics",
        "domain": "NOAA_SST",
        "seeds": seeds,
        "priors": priors,
        "n_rows": len(all_rows),
        "ranking": ranking_sorted,
        "preferred_regime": preferred,
        "diffusion_family_preferred": diffusion_family,
        "per_seed": per,
        "note": "Third domain; expect diffusion/graph_diffusion over wave/instantaneous.",
    }
    (out_dir / "summary_pooled.json").write_text(json.dumps(payload, indent=2))

    md = [
        "# SST Propagation-Dynamics prior ablation (Domain III)",
        "",
        "Fair compare under identical α / response / budget. **Data chooses regime.**",
        "",
        f"- seeds={seeds}, priors={priors}, rows={len(all_rows)}",
        f"- preferred=`{preferred}`  diffusion_family={'YES' if diffusion_family else 'NO'}",
        "",
        "| rank | prior | mse | mean_lag | rel_geom | geom gate | ones gate |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for i, b in enumerate(ranking_sorted, 1):
        md.append(
            f"| {i} | `{b['prior']}` | {b['mse']:.4f} | {b['mean_lag']:.2f} | "
            f"{b['boot_rel_geom']['mean']:.4f} | "
            f"{'PASS' if b['gates']['beats_null_geom'] else 'FAIL'} | "
            f"{'PASS' if b['gates']['beats_ones'] else 'FAIL'} |"
        )
    md += [
        "",
        "## Packaging gate",
        "",
        f"- **diffusion_family_preferred**: **{'YES' if diffusion_family else 'NO'}**",
        "",
        "Target for third-domain triangle: SST → diffusion (vs STEAD wave, EEG instantaneous).",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[sst-regime] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
