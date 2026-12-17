# -*- coding: utf-8 -*-
"""EEG Phase-B RDG closure v2 — robust retry after v1 FAIL.

v1: global-mean quadratic RDG failed transfer (C1/C2/B2).
v2:
  - median aggregate
  - linear dict softplus(b0+b1 r̂) by default
  - subject-matched freeze when mine subject has ≥2 windows
  - trim extreme free-mse windows before aggregate

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_alpha_rdg_closure_v2.py \\
    --output-dir outputs/propagation_dynamics/eeg_alpha_rdg_closure_v2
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

from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)

PRIOR = "instantaneous"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-epochs", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=300)
    p.add_argument("--shared-pool", type=int, default=16)
    p.add_argument("--mine-seed", type=int, default=42)
    p.add_argument("--eval-seeds", type=str, default="43,44")
    p.add_argument("--dict", type=str, choices=("linear", "quad"), default="linear")
    p.add_argument("--agg", type=str, choices=("mean", "median"), default="median")
    p.add_argument("--subject-match", action="store_true", default=True)
    p.add_argument("--no-subject-match", action="store_false", dest="subject_match")
    p.add_argument("--trim-frac", type=float, default=0.15)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/eeg_alpha_rdg_closure_v2",
    )
    return p.parse_args()


def rdg_alpha_matrix(
    dist: torch.Tensor,
    b0: float,
    b1: float,
    b2: float,
    *,
    linear: bool,
) -> torch.Tensor:
    n = dist.size(0)
    eye = torch.eye(n, device=dist.device, dtype=torch.bool)
    off = dist[~eye]
    mean = off.mean().clamp_min(1e-6)
    r = dist / mean
    z = torch.as_tensor(b0, device=dist.device, dtype=dist.dtype) + torch.as_tensor(
        b1, device=dist.device, dtype=dist.dtype
    ) * r
    if not linear:
        z = z + torch.as_tensor(b2, device=dist.device, dtype=dist.dtype) * r * r
    return F.softplus(z) * (~eye).to(dtype=dist.dtype)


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
        length_scale=0.05,
        wave_lag_mode="geometry",
    )


def shared_and_ds(args: argparse.Namespace, seed: int, device: torch.device):
    ds = EEGHuygensWindowDataset(
        data_dir=args.data_dir,
        split=args.split,
        max_epochs=args.max_epochs,
        epoch_sec=args.epoch_sec,
        seq_len=args.seq_len,
        seed=seed,
        synthetic_if_missing=True,
    )
    cfg = make_cfg(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    shared = fit_shared_response(pool, PRIOR, cfg, device, steps=args.shared_steps)
    return ds, cfg, shared["state_dict"]


def agg(vals: list[float], how: str) -> float:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.median(a) if how == "median" else np.mean(a))


def trim_by_mse(records: list[dict], frac: float) -> list[dict]:
    if frac <= 0 or len(records) < 8:
        return records
    mses = np.asarray([r["mse_free"] for r in records], dtype=np.float64)
    lo, hi = np.quantile(mses, [frac, 1.0 - frac])
    kept = [r for r in records if lo <= r["mse_free"] <= hi]
    return kept if len(kept) >= 4 else records


def mine_online(args: argparse.Namespace, device: torch.device) -> dict:
    seed = int(args.mine_seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    linear = args.dict == "linear"
    print(
        f"[eeg-rdg-v2] mining seed={seed} dict={args.dict} agg={args.agg} "
        f"subject_match={args.subject_match} trim={args.trim_frac}",
        flush=True,
    )
    ds, cfg, resp = shared_and_ds(args, seed, device)
    recs: list[dict] = []
    for i in range(len(ds)):
        sample = ds[i]
        inv = RegimeDistanceInverter(PRIOR, cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        fit = inv.invert_event(
            sample["x"].to(device),
            sample["dist_ij_km"].to(device),
            sample["dt_sec"].to(device),
            sample["p_rel_sec"].to(device),
        )
        recs.append(
            {
                "subject_id": str(sample["subject_id"]),
                "b0": float(fit["b0"]),
                "b1": float(fit["b1"]),
                "b2": 0.0 if linear else float(fit["b2"]),
                "mse_free": float(fit["pred_mse"]),
            }
        )
        if (i + 1) % 8 == 0 or i + 1 == len(ds):
            r = recs[-1]
            print(
                f"[eeg-rdg-v2] mine {i+1}/{len(ds)} "
                f"b0={r['b0']:.3f} b1={r['b1']:.3f} b2={r['b2']:.3f}",
                flush=True,
            )

    trimmed = trim_by_mse(recs, args.trim_frac)
    b0 = agg([r["b0"] for r in trimmed], args.agg)
    b1 = agg([r["b1"] for r in trimmed], args.agg)
    b2 = 0.0 if linear else agg([r["b2"] for r in trimmed], args.agg)

    by_s: dict[str, list[dict]] = defaultdict(list)
    for r in trimmed:
        by_s[r["subject_id"]].append(r)
    per_subj: dict[str, dict] = {}
    for sid, lst in by_s.items():
        if len(lst) < 2:
            continue
        per_subj[sid] = {
            "b0": agg([x["b0"] for x in lst], args.agg),
            "b1": agg([x["b1"] for x in lst], args.agg),
            "b2": 0.0 if linear else agg([x["b2"] for x in lst], args.agg),
            "n": len(lst),
        }

    b1s = np.asarray([r["b1"] for r in trimmed], dtype=np.float64)
    b2s = np.asarray([r["b2"] for r in trimmed], dtype=np.float64)
    return {
        "mine_seed": seed,
        "prior": PRIOR,
        "dict": args.dict,
        "agg": args.agg,
        "subject_match": bool(args.subject_match),
        "trim_frac": float(args.trim_frac),
        "n_raw": len(recs),
        "n_trim": len(trimmed),
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "b1_sign_pos": float((b1s > 0).mean()),
        "b2_sign_neg": float((b2s < 0).mean()) if not linear else 1.0,
        "b1_std": float(b1s.std()),
        "b2_std": float(b2s.std()) if not linear else 0.0,
        "per_subject": per_subj,
        "n_subjects_matched": len(per_subj),
        "hypothesis": (
            f"Under instantaneous EEG, robust {args.dict} RDG "
            f"(agg={args.agg}, subject_match={args.subject_match}) is a named frozen α "
            "that explains free-α on held-out seeds; wrong RDG does not."
        ),
    }


def coeffs_for(sample: dict, mined: dict, args: argparse.Namespace) -> tuple[float, float, float, str]:
    sid = str(sample["subject_id"])
    if args.subject_match and sid in mined["per_subject"]:
        d = mined["per_subject"][sid]
        return float(d["b0"]), float(d["b1"]), float(d["b2"]), "subject"
    return float(mined["b0"]), float(mined["b1"]), float(mined["b2"]), "global"


def eval_seed(
    args: argparse.Namespace,
    *,
    mined: dict,
    seed: int,
    device: torch.device,
) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    linear = args.dict == "linear"
    print(f"[eeg-rdg-v2] eval seed={seed}…", flush=True)
    ds, cfg, resp = shared_and_ds(args, seed, device)
    rows: list[dict] = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        inv = RegimeDistanceInverter(PRIOR, cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})

        b0, b1, b2, src = coeffs_for(sample, mined, args)
        with torch.no_grad():
            inv.b0.fill_(0.5413)
            inv.b1.zero_()
            inv.b2.zero_()
        mse_ones = float(inv.eval_with_alpha(x, dist, dt, p, inv.alpha_matrix(dist)))
        a_named = rdg_alpha_matrix(dist, b0, b1, b2, linear=linear)
        a_wrong = rdg_alpha_matrix(dist, b0, -b1, (-b2 if not linear else 0.0), linear=linear)
        mse_named = float(inv.eval_with_alpha(x, dist, dt, p, a_named))
        mse_wrong = float(inv.eval_with_alpha(x, dist, dt, p, a_wrong))
        fit = inv.invert_event(x, dist, dt, p)
        mse_free = float(fit["pred_mse"])

        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 31 * i + 7)
        inv_g = RegimeDistanceInverter(PRIOR, cfg).to(device)
        inv_g.load_response({k: v.to(device) for k, v in resp.items()})
        fit_g = inv_g.invert_event(x, scramble_geometry_null(dist, gen=gen), dt, p)

        rows.append(
            {
                "seed": seed,
                "source_id": sample["source_id"],
                "subject_id": sample["subject_id"],
                "coeff_src": src,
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
                f"[eeg-rdg-v2] s{seed} {i+1}/{len(ds)} src={src} "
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
    linear = args.dict == "linear"

    mined = mine_online(args, device)
    (out_dir / "hypothesis_mine.json").write_text(json.dumps(mined, indent=2))
    b1_agree = max(mined["b1_sign_pos"], 1.0 - mined["b1_sign_pos"])
    b2_agree = 1.0 if linear else max(mined["b2_sign_neg"], 1.0 - mined["b2_sign_neg"])
    print(
        f"[eeg-rdg-v2] global b0={mined['b0']:.4f} b1={mined['b1']:.4f} b2={mined['b2']:.4f} "
        f"agree b1={b1_agree:.2f} b2={b2_agree:.2f} n_subj_match={mined['n_subjects_matched']}",
        flush=True,
    )

    all_rows: list[dict] = []
    for seed in eval_seeds:
        all_rows.extend(eval_seed(args, mined=mined, seed=seed, device=device))

    block = {
        "n": len(all_rows),
        "prior": PRIOR,
        "frac_subject_coeffs": float(np.mean([r["coeff_src"] == "subject" for r in all_rows])),
        "mse_free": float(np.mean([r["mse_free"] for r in all_rows])),
        "mse_ones": float(np.mean([r["mse_ones"] for r in all_rows])),
        "mse_named": float(np.mean([r["mse_named"] for r in all_rows])),
        "mse_wrong": float(np.mean([r["mse_wrong"] for r in all_rows])),
        "boot_named_beats_ones": subject_boot(all_rows, "delta_ones_minus_named", 21, args.bootstrap),
        "boot_wrong_worse_named": subject_boot(all_rows, "delta_wrong_minus_named", 22, args.bootstrap),
        "boot_geom_free": subject_boot(all_rows, "delta_geom_free", 23, args.bootstrap),
        "mean_rel_named_vs_free": float(np.mean([r["rel_named_vs_free"] for r in all_rows])),
        "median_rel_named_vs_free": float(np.median([r["rel_named_vs_free"] for r in all_rows])),
        "mean_rel_wrong_vs_free": float(np.mean([r["rel_wrong_vs_free"] for r in all_rows])),
    }

    gates = {
        "C1_named_within_5pct_of_free": bool(block["mean_rel_named_vs_free"] <= 0.05),
        "C2_named_beats_ones": bool(block["boot_named_beats_ones"]["ci_lo"] > 0),
        "C3_free_geom_bound": bool(block["boot_geom_free"]["ci_lo"] > 0),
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

    # strip per_subject from summary payload size in printed md only; keep in mine json
    payload = {
        "version": "eeg_rdg_v2_robust",
        "hypothesis": {k: v for k, v in mined.items() if k != "per_subject"},
        "n_subjects_matched": mined["n_subjects_matched"],
        "block": block,
        "gates": gates,
        "closure_pass": closure_pass,
    }
    (out_dir / "summary_pooled.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "rows.json").write_text(json.dumps(all_rows, indent=2))

    md = [
        "# EEG α RDG closure v2 (robust — instantaneous)",
        "",
        mined["hypothesis"],
        "",
        f"- dict=`{args.dict}`, agg=`{args.agg}`, subject_match={args.subject_match}, trim={args.trim_frac}",
        f"- mined global: b0={mined['b0']:.4f}, b1={mined['b1']:.4f}, b2={mined['b2']:.4f}",
        f"- B2′ agree b1={b1_agree:.2f}, b2={b2_agree:.2f}; matched subjects={mined['n_subjects_matched']}",
        f"- frac eval using subject coeffs={block['frac_subject_coeffs']:.2f}, n={block['n']}",
        "",
        "| probe | mse |",
        "|---|---:|",
        f"| free α | {block['mse_free']:.4f} |",
        f"| named RDG | {block['mse_named']:.4f} |",
        f"| α≡1 | {block['mse_ones']:.4f} |",
        f"| wrong RDG | {block['mse_wrong']:.4f} |",
        "",
        f"- mean rel (named−free)/free = {block['mean_rel_named_vs_free']:.4f}",
        f"- median rel (named−free)/free = {block['median_rel_named_vs_free']:.4f}",
        f"- mean rel (wrong−free)/free = {block['mean_rel_wrong_vs_free']:.4f}",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        if isinstance(v, bool):
            md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
        else:
            md.append(f"- `{k}`: {v}")
    md += ["", f"- **closure_pass**: **{'YES' if closure_pass else 'NO'}**", ""]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[eeg-rdg-v2] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
