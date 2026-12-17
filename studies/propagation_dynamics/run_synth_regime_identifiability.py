# -*- coding: utf-8 -*-
"""T1: Synthetic regime identifiability (α≡1 probe — prior family, not α soak).

Decision rule I:
  For each candidate r in fixed inventory, fit shared response under α≡1,
  score = mean next-step MSE (α≡1). Predict argmin score.
Secondary report: geom-scramble Δ under α≡1 (sanity).

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_synth_regime_identifiability.py --device cuda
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

from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from hnf.propagation_dynamics.synth_regime import REGIME_INVENTORY, make_synth_dataset

# Generation / probe hyperparameters (matched budget across candidates)
IDENT_CFG = dict(
    steps=80,
    lr=5e-2,
    alpha_prior=1e-2,
    freeze_self=True,
    freeze_response=True,
    horizon=5,
    context_frac=0.5,
    next_step_weight=0.5,
    gamma=4.0,  # sharper instantaneous
    wave_speed=0.5,  # larger lags for wave
    diffusivity=0.15,
    diff_time=1.0,
    length_scale=0.25,
    wave_lag_mode="geometry",
)

GEN_KW = dict(
    gamma=4.0,
    wave_speed=0.5,
    diffusivity=0.15,
    diff_time=1.0,
    length_scale=0.25,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-windows", type=int, default=20)
    p.add_argument("--n-nodes", type=int, default=16)
    p.add_argument("--t-steps", type=int, default=48)
    p.add_argument("--noise", type=float, default=0.03)
    p.add_argument("--shared-pool", type=int, default=8)
    p.add_argument("--shared-steps", type=int, default=120)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/synth_regime_ident_v1",
    )
    return p.parse_args()


def ones_mse(inv: RegimeDistanceInverter, x, dist, dt, p) -> float:
    with torch.no_grad():
        inv.b0.fill_(0.5413)
        inv.b1.zero_()
        inv.b2.zero_()
        return float(inv.eval_with_alpha(x, dist, dt, p, inv.alpha_matrix(dist)))


def score_prior(
    samples: list[dict],
    prior: str,
    device: torch.device,
    *,
    shared_steps: int,
    shared_pool: int,
    seed: int,
) -> dict:
    cfg = RegimeInvertConfig(**IDENT_CFG)
    torch.manual_seed(seed)
    pool = samples[: min(shared_pool, len(samples))]
    shared = fit_shared_response(pool, prior, cfg, device, steps=shared_steps)
    resp = shared["state_dict"]
    mses, deltas, lags = [], [], []
    for i, sample in enumerate(samples):
        inv = RegimeDistanceInverter(prior, cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in resp.items()})
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dt = sample["dt_sec"].to(device)
        p = sample["p_rel_sec"].to(device)
        mse = ones_mse(inv, x, dist, dt, p)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 31 * i + 5)
        mse_g = ones_mse(inv, x, scramble_geometry_null(dist, gen=gen), dt, p)
        # lag fingerprint from prior forward
        with torch.no_grad():
            amp, lag = inv.prior(
                dist.unsqueeze(0),
                dt.view(1),
                None,
                lag_mode=cfg.wave_lag_mode if prior in {"wave", "huygens"} else "geometry",
            )
        mses.append(mse)
        deltas.append(mse_g - mse)
        lags.append(float(lag.float().mean().cpu()))
    return {
        "prior": prior,
        "mse_ones": float(np.mean(mses)),
        "delta_geom_ones": float(np.mean(deltas)),
        "mean_lag": float(np.mean(lags)),
    }


def identify(scores: list[dict]) -> str:
    """I: argmin α≡1 MSE (primary); tie-break larger geom Δ."""
    ranked = sorted(scores, key=lambda s: (s["mse_ones"], -s["delta_geom_ones"]))
    return str(ranked[0]["prior"])


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    inventory = list(REGIME_INVENTORY)

    conf = {gt: {pr: 0 for pr in inventory} for gt in inventory}
    details = []

    for gt in inventory:
        for seed in seeds:
            print(f"[t1] GT={gt} seed={seed} simulate…", flush=True)
            samples = make_synth_dataset(
                gt,
                args.n_windows,
                base_seed=seed * 10007,
                n_nodes=args.n_nodes,
                t_steps=args.t_steps,
                noise=args.noise,
                **GEN_KW,
            )
            scores = []
            for prior in inventory:
                print(f"[t1]   score prior={prior}…", flush=True)
                sc = score_prior(
                    samples,
                    prior,
                    device,
                    shared_steps=args.shared_steps,
                    shared_pool=args.shared_pool,
                    seed=seed,
                )
                scores.append(sc)
                print(
                    f"[t1]   {prior}: ones={sc['mse_ones']:.5f} "
                    f"Δgeom={sc['delta_geom_ones']:.5f} lag={sc['mean_lag']:.2f}",
                    flush=True,
                )
            pred = identify(scores)
            conf[gt][pred] += 1
            details.append({"gt": gt, "seed": seed, "pred": pred, "scores": scores})
            print(f"[t1] GT={gt} seed={seed} → pred={pred}", flush=True)

    n_total = sum(conf[gt][pr] for gt in inventory for pr in inventory)
    n_correct = sum(conf[gt][gt] for gt in inventory)
    acc = n_correct / max(n_total, 1)
    row_ok = all(
        conf[gt][gt] == max(conf[gt][pr] for pr in inventory) and conf[gt][gt] > 0
        for gt in inventory
    )
    t1_pass = bool(acc >= 0.75 and row_ok)

    payload = {
        "framework": "propagation_dynamics_T1_synth_identifiability",
        "probe": "alpha_equiv_1_mse",
        "inventory": inventory,
        "n_windows": args.n_windows,
        "seeds": seeds,
        "confusion": conf,
        "accuracy": acc,
        "chance": 0.25,
        "row_diagonal_dominant": row_ok,
        "t1_pass": t1_pass,
        "details": details,
        "decision_rule": "argmin mse under α≡1 (fixed inventory, matched budget)",
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2))

    header = "| GT \\ pred | " + " | ".join(f"`{p}`" for p in inventory) + " |"
    sep = "|---|" + "|".join(["---:"] * len(inventory)) + "|"
    lines = [
        "# T1 — Synthetic regime identifiability",
        "",
        "Fixed inventory + fixed rule \(\\mathcal{I}\): score = next-step MSE under **α≡1** "
        "(prior family probe; α not allowed to soak regime differences).",
        "",
        f"- windows/GT={args.n_windows}, seeds={seeds}, nodes={args.n_nodes}",
        f"- accuracy={acc:.3f} (chance=0.25)",
        f"- row diagonal dominant: **{'YES' if row_ok else 'NO'}**",
        f"- **t1_pass**: **{'YES' if t1_pass else 'NO'}** (acc≥0.75 ∧ row-diag)",
        "",
        header,
        sep,
    ]
    for gt in inventory:
        row = " | ".join(str(conf[gt][pr]) for pr in inventory)
        lines.append(f"| `{gt}` | {row} |")
    lines += [
        "",
        "## Claim language",
        "",
        "If t1_pass: *Propagation regime is identifiable under a fixed inventory "
        "and decision rule on synthetic systems with known ground-truth regime.*",
        "",
        "Necessary for upgrading three case studies to a classification framework; "
        "not sufficient alone (needs T2–T4 on real domains).",
        "",
    ]
    (out / "AGGREGATE.md").write_text("\n".join(lines))
    print((out / "AGGREGATE.md").read_text())
    print(f"[t1] done → {out}", flush=True)


if __name__ == "__main__":
    main()
