# -*- coding: utf-8 -*-
"""Dist-only geometry CF: free_adj must be insensitive to electrode distances.

For models that do not use dist in K_prior, scrambling dist while keeping the
fitted coupling fixed should leave MSE ~unchanged (CF-geom FAIL / ~0).
For instantaneous+α, scrambling dist must hurt (CF-geom PASS).

This corrects the unfair comparison where free_adj was tested by permuting
its learned weights (always hurts overfit couplings).

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_dist_only_cf.py --max-epochs 128 --seeds 42,43,44 --device cuda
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
from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from studies.eeg.run_eeg_baseline_ablation import subject_boot
from studies.eeg.run_eeg_baseline_cf_pareto import fit_free_adj_model, fit_local, make_cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="external_data/eeg_adftd")
    p.add_argument("--split", default="val")
    p.add_argument("--max-epochs", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=300)
    p.add_argument("--shared-pool", type=int, default=32)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--output-dir",
        default="outputs/propagation_dynamics/eeg_dist_only_cf_v1",
    )
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_rows = []
    cfg = make_cfg(args)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ds = EEGHuygensWindowDataset(
            data_dir=args.data_dir,
            split=args.split,
            max_epochs=args.max_epochs,
            seed=seed,
            epoch_sec=2.0,
            seq_len=80,
            synthetic_if_missing=True,
        )
        pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
        shared = fit_shared_response(pool, "instantaneous", cfg, device, steps=args.shared_steps)
        rows = []
        for i in range(len(ds)):
            sample = ds[i]
            x = sample["x"].to(device)
            dist = sample["dist_ij_km"].to(device)
            p = sample["p_rel_sec"].to(device)
            dt = sample["dt_sec"].to(device)
            sid = sample["source_id"]
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31 * i + 5)
            dist_g = scramble_geometry_null(dist, gen=gen)

            inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
            inv.load_response({k: v.to(device) for k, v in shared["state_dict"].items()})
            fit = inv.invert_event(x, dist, dt, p)
            alpha = fit["alpha"]
            mse_o = float(fit["pred_mse"])
            mse_o_g = inv.eval_with_alpha(x, dist_g, dt, p, alpha)

            free, _amp = fit_free_adj_model(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
            mse_f = free.eval_mse(x, dist, dt, p, horizon=args.horizon)
            # dist-only: same fitted amp/response, only dist tensor changes (unused by free prior)
            mse_f_g = free.eval_mse(x, dist_g, dt, p, horizon=args.horizon)

            local = fit_local(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
            mse_l = local.eval_mse(x, dist, dt, p, horizon=args.horizon)
            mse_l_g = local.eval_mse(x, dist_g, dt, p, horizon=args.horizon)

            row = {
                "seed": seed,
                "source_id": sid,
                "subject_id": sample["subject_id"],
                "mse_ours": mse_o,
                "mse_free": mse_f,
                "mse_local": mse_l,
                "cf_dist_ours": mse_o_g - mse_o,
                "cf_dist_free": mse_f_g - mse_f,
                "cf_dist_local": mse_l_g - mse_l,
            }
            rows.append(row)
            print(
                f"[dist-cf] s{seed} {len(rows)}/{len(ds)} {sid} "
                f"oursΔ={row['cf_dist_ours']:.4f} freeΔ={row['cf_dist_free']:.4f} localΔ={row['cf_dist_local']:.4f}",
                flush=True,
            )
        all_rows.extend(rows)
        (out_dir / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
        (out_dir / f"seed_{seed}" / "per_epoch.json").write_text(json.dumps(rows, indent=2))

    pooled = {
        "n_rows": len(all_rows),
        "seeds": seeds,
        "boot_ours": subject_boot(all_rows, "cf_dist_ours", 901, args.bootstrap),
        "boot_free": subject_boot(all_rows, "cf_dist_free", 902, args.bootstrap),
        "boot_local": subject_boot(all_rows, "cf_dist_local", 903, args.bootstrap),
    }
    pooled["gates"] = {
        "ours_sensitive_to_dist": bool(pooled["boot_ours"]["ci_lo"] > 0),
        "free_insensitive_to_dist": bool(abs(pooled["boot_free"]["mean"]) < 1e-6)
        or (pooled["boot_free"]["ci_hi"] < 0.002 and pooled["boot_free"]["ci_lo"] > -0.002),
        "local_insensitive_to_dist": bool(abs(pooled["boot_local"]["mean"]) < 1e-6),
    }
    pooled["geometry_specificity"] = bool(
        pooled["gates"]["ours_sensitive_to_dist"]
        and pooled["gates"]["free_insensitive_to_dist"]
        and pooled["gates"]["local_insensitive_to_dist"]
    )
    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))
    md = [
        "# Dist-only geometry CF (fair test)",
        "",
        "Scramble **electrode distances only**; keep fitted couplings fixed.",
        "",
        f"- ours CF Δ: {pooled['boot_ours']}",
        f"- free  CF Δ: {pooled['boot_free']}",
        f"- local CF Δ: {pooled['boot_local']}",
        "",
        "## Gates",
        "",
    ]
    for k, v in pooled["gates"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        f"- **geometry_specificity**: **{'YES' if pooled['geometry_specificity'] else 'NO'}**",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())


if __name__ == "__main__":
    main()
