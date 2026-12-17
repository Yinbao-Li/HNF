# -*- coding: utf-8 -*-
"""Huygens-only EEG clinical probe: invert α then HC/AD/FTD group contrasts.

Design (locked):
  - prior = geometric Huygens lag τ≈r/c (no instantaneous endpoint)
  - nodes = electrodes; learn distance-structured α (b0,b1,b2)
  - subject-balanced epoch sampling across the full AHEPA cohort
  - scientific endpoint = subject-level propagation-pattern differences

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_huygens_clinical_group_probe.py \\
    --epochs-per-subject 4 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/huygens_deviation/eeg_huygens_clinical_probe_v1
"""

from __future__ import annotations

import argparse
import json
import subprocess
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
    p.add_argument(
        "--band",
        type=str,
        default="",
        help="Optional band: delta|theta|alpha|beta (default broadband)",
    )
    p.add_argument("--epochs-per-subject", type=int, default=4)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=400)
    p.add_argument("--shared-pool", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--wave-speed", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--scalp-radius", type=float, default=0.1)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--context-frac", type=float, default=0.5)
    p.add_argument("--next-step-weight", type=float, default=0.5)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/eeg_huygens_clinical_probe_v1",
    )
    p.add_argument("--skip-analyze", action="store_true")
    return p.parse_args()


def make_cfg(args: argparse.Namespace) -> EventInvertConfig:
    return EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        tt_align=0.0,
        wave_speed_km_s=args.wave_speed,
        gamma=args.gamma,
        lag_mode="geometry",
        freeze_self=True,
        init_w_self=0.0,
        init_w_nb=1.0,
        horizon=args.horizon,
        context_frac=args.context_frac,
        next_step_weight=args.next_step_weight,
        freeze_response=True,
    )


def _balanced_indices(ds: EEGHuygensWindowDataset, k_per_subj: int, seed: int) -> list[int]:
    """Up to k epochs per subject (subject-blocked coverage)."""
    by: dict[str, list[int]] = defaultdict(list)
    for local_i, base_i in enumerate(ds._indices):
        raw = ds.base[base_i]
        by[str(raw["subject_id"])].append(local_i)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for sid in sorted(by.keys()):
        opts = by[sid]
        if len(opts) <= k_per_subj:
            chosen.extend(opts)
        else:
            chosen.extend(rng.choice(opts, size=k_per_subj, replace=False).tolist())
    return sorted(chosen)


def run_seed(args: argparse.Namespace, seed: int, device: torch.device, out_dir: Path) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Collect subject-balanced samples across train/val/test (exploratory cohort map).
    samples = []
    for split in ("train", "val", "test"):
        ds = EEGHuygensWindowDataset(
            data_dir=args.data_dir,
            split=split,
            max_epochs=None,
            epoch_sec=args.epoch_sec,
            seq_len=args.seq_len,
            scalp_radius=args.scalp_radius,
            band=args.band or None,
            seed=seed,
            synthetic_if_missing=False,
        )
        idx = _balanced_indices(ds, args.epochs_per_subject, seed + hash(split) % 10007)
        for i in idx:
            s = ds[i]
            s["_split"] = split
            samples.append(s)

    # Deduplicate by source_id if any overlap (shouldn't across splits)
    seen = set()
    uniq = []
    for s in samples:
        if s["source_id"] in seen:
            continue
        seen.add(s["source_id"])
        uniq.append(s)
    samples = uniq

    cfg = make_cfg(args)
    pool_n = min(int(args.shared_pool), len(samples))
    pool = samples[:pool_n]
    print(
        f"[huygens-clinical] seed={seed} n_epochs={len(samples)} "
        f"n_subj={len({s['subject_id'] for s in samples})} fit shared on {pool_n}…",
        flush=True,
    )
    shared = fit_shared_response_alpha_one(pool, cfg, device, steps=args.shared_steps)
    resp_state = shared["state_dict"]

    seed_dir = out_dir / f"seed_{seed}" / "alpha"
    seed_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def invert(x, dist, dt, p) -> dict:
        inv = DistanceAlphaInverter(cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp_state.items()})
        return inv.invert_event(x, dist, dt, p)

    def ones_mse(x, dist, dt, p) -> float:
        inv = DistanceAlphaInverter(cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp_state.items()})
        with torch.no_grad():
            inv.b0.fill_(0.5413)
            inv.b1.fill_(0.0)
            inv.b2.fill_(0.0)
            n = x.size(0) if x.ndim == 2 else x.size(1)
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            a2d = inv.alpha_matrix(dist)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
            dist_b = dist.unsqueeze(0)
            dt_b = dt.view(1) if dt.ndim == 0 else dt
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            p_b = p.unsqueeze(0)
            return float(inv._pred_loss(xx, alpha, dist_b, dt_b, mask, p_b).cpu())

    for i, sample in enumerate(samples):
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
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "clinical_group": sample["clinical_group"],
            "split": sample.get("_split", ""),
            "seed": seed,
            "mse": mse,
            "mse_ones": mse_1,
            "mse_null_wave": mse_w,
            "mse_null_geom": mse_g,
            "alpha_dev": float(fit["alpha_dev"]),
            "b0": float(fit["b0"]),
            "b1": float(fit["b1"]),
            "b2": float(fit["b2"]),
            "delta_vs_ones": mse_1 - mse,
            "delta_vs_wave": mse_w - mse,
            "delta_vs_geom": mse_g - mse,
            "rel_vs_ones": (mse_1 - mse) / max(mse, eps),
            "rel_vs_wave": (mse_w - mse) / max(mse, eps),
            "rel_vs_geom": (mse_g - mse) / max(mse, eps),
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
        if (i + 1) % 10 == 0 or i + 1 == len(samples):
            print(
                f"[huygens-clinical] s{seed} {i+1}/{len(samples)} {sid} "
                f"{row['clinical_group']} b1={row['b1']:.3f} relG={row['rel_vs_geom']:.3f}",
                flush=True,
            )

    (out_dir / f"seed_{seed}" / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    summary = {
        "seed": seed,
        "n_epochs": len(rows),
        "n_subjects": len({r["subject_id"] for r in rows}),
        "group_counts_epochs": {
            g: sum(1 for r in rows if r["clinical_group"] == g) for g in ("HC", "AD", "FTD")
        },
        "shared_w_nb": shared["w_nb"],
        "lag_mode": "geometry",
        "note": "Huygens-only clinical probe; no instantaneous endpoint",
    }
    (out_dir / f"seed_{seed}" / "summary.json").write_text(json.dumps(summary, indent=2))
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    protocol = {
        "question": "Do Huygens graph-propagation patterns (α|K_H) differ across HC/AD/FTD?",
        "prior": "geometric Huygens lag τ≈r/c",
        "band": args.band or "broadband",
        "object": ["b0", "b1", "b2", "alpha_dev", "delta_vs_ones", "delta_vs_geom"],
        "unit": "subject mean over epochs/seeds",
        "not_claimed": ["α as latency", "clinical biomarker", "instantaneous regime"],
        "data": "OpenNeuro ds004504 / external_data/eeg_adftd",
        "epochs_per_subject": args.epochs_per_subject,
        "wave_speed": args.wave_speed,
        "horizon": args.horizon,
    }
    (out_dir / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2))

    all_rows = []
    for s in seeds:
        all_rows.extend(run_seed(args, s, device, out_dir))
    (out_dir / "per_epoch_pooled.json").write_text(json.dumps(all_rows, indent=2))

    if not args.skip_analyze:
        cmd = [
            sys.executable,
            str(ROOT / "studies/eeg/analyze_eeg_huygens_clinical_groups.py"),
            "--input-dir",
            str(out_dir),
            "--output-dir",
            str(out_dir / "clinical_groups"),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
    print(f"[huygens-clinical] done → {out_dir}")


if __name__ == "__main__":
    main()
