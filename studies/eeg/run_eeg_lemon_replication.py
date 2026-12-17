# -*- coding: utf-8 -*-
"""Independent-cohort replication on MPI-LEMON (Propagation Dynamics).

Pre-registered replication gates (same defs as ds004504 harden):
  R1  instantaneous preferred vs wave on LEMON (matched budget, small ablation)
  R2  G1 α beats α≡1 (CF)
  R3  G4 CF α on wrong geometry
  R4  G6 CF permute α

Success: R2∧R3∧R4 PASS on subject bootstrap; R1 instantaneous mse < wave mse.

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_lemon_replication.py \\
    --max-epochs 96 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/propagation_dynamics/eeg_lemon_replication_v1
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

from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.lemon_window_dataset import LemonPropagationWindowDataset
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from studies.eeg.run_eeg_instantaneous_harden import (
    ones_alpha,
    permute_alpha_edges,
    subject_boot,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_lemon")
    p.add_argument("--max-epochs", type=int, default=96)
    p.add_argument("--max-subjects", type=int, default=40)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=300)
    p.add_argument("--shared-pool", type=int, default=24)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/eeg_lemon_replication_v1",
    )
    return p.parse_args()


def make_cfg(args: argparse.Namespace) -> RegimeInvertConfig:
    return RegimeInvertConfig(
        steps=args.steps,
        lr=5e-2,
        alpha_prior=1e-2,
        freeze_self=True,
        freeze_response=True,
        horizon=args.horizon,
        gamma=2.0,
        wave_speed=2.0,
    )


def run_seed(args, seed, device, out_dir) -> tuple[dict, list]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = LemonPropagationWindowDataset(
        data_dir=args.data_dir,
        max_epochs=args.max_epochs,
        max_subjects=args.max_subjects,
        seed=seed,
        epoch_sec=2.0,
        seq_len=80,
        epochs_per_subject=3,
    )
    cfg = make_cfg(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    print(f"[lemon-repl] seed={seed} n={len(ds)} shared-fit…", flush=True)
    shared_i = fit_shared_response(pool, "instantaneous", cfg, device, steps=args.shared_steps)
    shared_w = fit_shared_response(pool, "wave", cfg, device, steps=args.shared_steps)

    rows = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        n = int(sample["n_stations"])
        sid = sample["source_id"]

        inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in shared_i["state_dict"].items()})
        fit = inv.invert_event(x, dist, dt, p)
        alpha = fit["alpha"]
        mse_i = float(fit["pred_mse"])
        mse_ones = inv.eval_with_alpha(x, dist, dt, p, ones_alpha(n, device))

        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        dist_g = scramble_geometry_null(dist, gen=gen_g)
        mse_cf_g = inv.eval_with_alpha(x, dist_g, dt, p, alpha)

        gen_a = torch.Generator(device=device)
        gen_a.manual_seed(seed + 53 * i + 7)
        mse_cf_a = inv.eval_with_alpha(x, dist, dt, p, permute_alpha_edges(alpha, gen_a))

        inv_w = RegimeDistanceInverter("wave", cfg).to(device)
        inv_w.load_response({k: v.to(device) for k, v in shared_w["state_dict"].items()})
        mse_w = float(inv_w.invert_event(x, dist, dt, p)["pred_mse"])

        eps = 1e-6
        row = {
            "seed": seed,
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "mse_instantaneous": mse_i,
            "mse_wave": mse_w,
            "mse_ones_cf": mse_ones,
            "mse_cf_wrong_geom": mse_cf_g,
            "mse_cf_alpha_perm": mse_cf_a,
            "delta_vs_ones": mse_ones - mse_i,
            "delta_cf_wrong_geom": mse_cf_g - mse_i,
            "delta_cf_alpha_perm": mse_cf_a - mse_i,
            "delta_inst_vs_wave": mse_w - mse_i,
            "rel_cf_wrong_geom": (mse_cf_g - mse_i) / max(mse_i, eps),
            "rel_cf_alpha_perm": (mse_cf_a - mse_i) / max(mse_i, eps),
            "b1": float(fit["b1"]),
        }
        rows.append(row)
        print(
            f"[lemon-repl] s{seed} {len(rows)}/{len(ds)} {sid} "
            f"inst={mse_i:.4f} wave={mse_w:.4f} cfG={mse_cf_g:.4f}",
            flush=True,
        )

    def gate(b):
        return bool(np.isfinite(b["ci_lo"]) and b["ci_lo"] > 0)

    summary = {
        "seed": seed,
        "n": len(rows),
        "mse_instantaneous": float(np.mean([r["mse_instantaneous"] for r in rows])),
        "mse_wave": float(np.mean([r["mse_wave"] for r in rows])),
        "boot_ones": subject_boot(rows, "delta_vs_ones", seed + 1, args.bootstrap),
        "boot_cf_geom": subject_boot(rows, "delta_cf_wrong_geom", seed + 2, args.bootstrap),
        "boot_cf_aperm": subject_boot(rows, "delta_cf_alpha_perm", seed + 3, args.bootstrap),
        "boot_inst_vs_wave": subject_boot(rows, "delta_inst_vs_wave", seed + 4, args.bootstrap),
    }
    summary["gates"] = {
        "R1_inst_beats_wave": gate(summary["boot_inst_vs_wave"]),
        "R2_beats_ones": gate(summary["boot_ones"]),
        "R3_cf_wrong_geom": gate(summary["boot_cf_geom"]),
        "R4_cf_alpha_perm": gate(summary["boot_cf_aperm"]),
    }
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (seed_dir / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    return summary, rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_rows = []
    per = []
    for seed in seeds:
        (out_dir / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
        summary, rows = run_seed(args, seed, device, out_dir)
        per.append(summary)
        all_rows.extend(rows)

    def gate(b):
        return bool(np.isfinite(b["ci_lo"]) and b["ci_lo"] > 0)

    pooled = {
        "cohort": "MPI-LEMON",
        "seeds": seeds,
        "n_rows": len(all_rows),
        "mse_instantaneous": float(np.mean([r["mse_instantaneous"] for r in all_rows])),
        "mse_wave": float(np.mean([r["mse_wave"] for r in all_rows])),
        "boot_ones": subject_boot(all_rows, "delta_vs_ones", 601, args.bootstrap),
        "boot_cf_geom": subject_boot(all_rows, "delta_cf_wrong_geom", 602, args.bootstrap),
        "boot_cf_aperm": subject_boot(all_rows, "delta_cf_alpha_perm", 603, args.bootstrap),
        "boot_inst_vs_wave": subject_boot(all_rows, "delta_inst_vs_wave", 604, args.bootstrap),
        "boot_rel_cf_geom": subject_boot(all_rows, "rel_cf_wrong_geom", 605, args.bootstrap),
        "per_seed_gates": {str(s["seed"]): s["gates"] for s in per},
    }
    pooled["gates"] = {
        "R1_inst_beats_wave": gate(pooled["boot_inst_vs_wave"]),
        "R2_beats_ones": gate(pooled["boot_ones"]),
        "R3_cf_wrong_geom": gate(pooled["boot_cf_geom"]),
        "R4_cf_alpha_perm": gate(pooled["boot_cf_aperm"]),
    }
    pooled["replication_pass"] = all(
        pooled["gates"][k] for k in ["R2_beats_ones", "R3_cf_wrong_geom", "R4_cf_alpha_perm"]
    )
    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))
    md = [
        "# LEMON independent-cohort replication",
        "",
        f"- seeds={seeds}, rows={len(all_rows)}",
        f"- mse instantaneous={pooled['mse_instantaneous']:.4f}, wave={pooled['mse_wave']:.4f}",
        "",
        "## Gates",
        "",
    ]
    for k, v in pooled["gates"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        f"- **replication_pass** (R2∧R3∧R4): **{'YES' if pooled['replication_pass'] else 'NO'}**",
        f"- boot CF geom: {pooled['boot_cf_geom']}",
        f"- boot rel CF geom: {pooled['boot_rel_cf_geom']}",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[lemon-repl] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
