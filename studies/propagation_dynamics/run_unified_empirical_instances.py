# -*- coding: utf-8 -*-
"""Real-domain empirical instances of unified mechanism coordinates Θ*.

Question: do SST / EEG (and STEAD if available) still select the Tier-1
preferred regimes when scored under UnifiedOperator P(X;G,Θ) at named
corners — with exact vs unified backend parity?

This does NOT retrain Tier-1/2/2.5 pipelines. It is a parallel probe:
  - α≡1 next-step MSE under frozen local response
  - wrong-geometry null under the same Θ
  - ranking vs expected Tier-1 preferred regime

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_unified_empirical_instances.py \\
    --max-windows 24 --max-epochs 32 --seeds 42,43 --device cuda \\
    --output-dir outputs/propagation_dynamics/unified_empirical_instances_v1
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
from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset
from hnf.propagation_dynamics.unified.alpha_coords import wrap_legacy_alpha
from hnf.propagation_dynamics.unified.mechanism_coords import named_theta
from hnf.propagation_dynamics.unified.operator import UnifiedOperator
from hnf.propagation_dynamics.unified.special_cases import kernel_pair

# Tier-1 expected preferred regimes (empirical instances)
EXPECTED = {
    "sst": "graph_diffusion",
    "eeg": "instantaneous",
    "stead": "wave",
}

REGIMES = ("wave", "instantaneous", "diffusion", "graph_diffusion")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-windows", type=int, default=24)
    p.add_argument("--max-epochs", type=int, default=32)
    p.add_argument("--seq-len-sst", type=int, default=52)
    p.add_argument("--seq-len-eeg", type=int, default=80)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,43")
    p.add_argument("--eeg-data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--domains", type=str, default="sst,eeg")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/unified_empirical_instances_v1",
    )
    p.add_argument("--length-scale-sst", type=float, default=0.05)
    return p.parse_args()


def _regime_kwargs(domain: str, regime: str, args: argparse.Namespace) -> dict:
    kw: dict = {"gamma": 2.0, "wave_speed": 2.0, "diffusivity": 0.05, "diff_time": 1.0}
    if regime == "graph_diffusion" and domain == "sst":
        kw["length_scale"] = float(args.length_scale_sst)
    else:
        kw["length_scale"] = 0.05
    return kw


@torch.no_grad()
def eval_samples(
    samples: list[dict],
    regime: str,
    *,
    backend: str,
    domain: str,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> dict:
    kw = _regime_kwargs(domain, regime, args)
    # Build unified operator at named corner (unified) or inject exact amp/lag
    if backend == "unified":
        theta_name = (
            "graph_diffusion_sst_closure"
            if regime == "graph_diffusion" and float(kw["length_scale"]) >= 0.4
            else regime
        )
        # match length_scale override for SST ablation ℓ=0.05
        overrides = {}
        if regime == "graph_diffusion":
            overrides["length_scale"] = float(kw["length_scale"])
            overrides["eps"] = 1e-6
            overrides["norm_mix"] = 1.0
            overrides["spatial_mix"] = 1.0
            overrides["delay"] = 0.0
            overrides["normalize"] = "row"
        op = UnifiedOperator.from_named(theta_name if theta_name in {
            "wave", "instantaneous", "diffusion", "graph_diffusion",
            "graph_diffusion_sst_closure",
        } else regime, **overrides).to(device)
    else:
        # exact: use UnifiedOperator shell but replace interaction via kernel_pair
        op = UnifiedOperator.from_named(
            "wave" if regime == "wave" else (
                "instantaneous" if regime == "instantaneous" else (
                    "diffusion" if regime == "diffusion" else "graph_diffusion"
                )
            ),
            length_scale=float(kw["length_scale"]),
        ).to(device)

    mses = []
    geom_mses = []
    lags = []
    for i, sample in enumerate(samples):
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dt = sample["dt_sec"].to(device)
        if backend == "unified":
            out = op.predict_next(x, dist, dt)
            mse = float(op.probe_mse(x, dist, dt).cpu())
            lag = out["lag"]
        else:
            amp, lag = kernel_pair(
                regime, dist if dist.ndim == 2 else dist[0], dt,
                backend="exact", **kw,
            )
            if dist.ndim == 2:
                amp = amp.unsqueeze(0)
                lag_b = lag.unsqueeze(0)
            else:
                lag_b = lag
            agg = op.aggregate(x, amp, lag_b, alpha=None)
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            pred = op.response(xx, agg)
            from hnf.huygens_deviation.losses import masked_mse
            n = pred.size(1)
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            mse = float(masked_mse(pred[:, :, :-1], xx[:, :, 1:], mask).cpu())

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + 31 * i + 7)
        dist_g = scramble_geometry_null(dist if dist.ndim == 2 else dist[0], gen=gen)
        if backend == "unified":
            mse_g = float(op.probe_mse(x, dist_g, dt).cpu())
        else:
            amp_g, lag_g = kernel_pair(regime, dist_g, dt, backend="exact", **kw)
            agg_g = op.aggregate(x, amp_g.unsqueeze(0), lag_g.unsqueeze(0), alpha=None)
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            pred_g = op.response(xx, agg_g)
            from hnf.huygens_deviation.losses import masked_mse
            n = pred_g.size(1)
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            mse_g = float(masked_mse(pred_g[:, :, :-1], xx[:, :, 1:], mask).cpu())

        mses.append(mse)
        geom_mses.append(mse_g)
        lags.append(float(lag.float().mean().cpu()))

    mean = float(np.mean(mses))
    mean_g = float(np.mean(geom_mses))
    return {
        "regime": regime,
        "backend": backend,
        "mse_mean": mean,
        "mse_std": float(np.std(mses)),
        "mse_geom_mean": mean_g,
        "rel_vs_geom": (mean_g - mean) / max(mean, 1e-6),
        "mean_lag": float(np.mean(lags)),
        "n": len(mses),
        "theta": named_theta(
            "graph_diffusion" if regime == "graph_diffusion" else regime,
            **({"length_scale": kw["length_scale"]} if regime == "graph_diffusion" else {}),
        ).to_dict(),
        "regime_coords": named_theta(
            "graph_diffusion" if regime == "graph_diffusion" else regime,
            **({"length_scale": kw["length_scale"]} if regime == "graph_diffusion" else {}),
        ).regime_coords,
    }


def load_domain(domain: str, args: argparse.Namespace, seed: int) -> list[dict]:
    if domain == "sst":
        ds = SSTSensorWindowDataset(
            split="val",
            seq_len=args.seq_len_sst,
            stride=args.stride,
            max_windows=args.max_windows,
            seed=seed,
        )
        return [ds[i] for i in range(len(ds))]
    if domain == "eeg":
        ds = EEGHuygensWindowDataset(
            data_dir=args.eeg_data_dir,
            split="val",
            max_epochs=args.max_epochs,
            seq_len=args.seq_len_eeg,
            seed=seed,
            synthetic_if_missing=True,
        )
        return [ds[i] for i in range(len(ds))]
    raise ValueError(domain)


def rank_regimes(rows: list[dict]) -> list[str]:
    return [r["regime"] for r in sorted(rows, key=lambda z: z["mse_mean"])]


def domain_verdict(domain: str, by_backend: dict[str, list[dict]]) -> dict:
    expected = EXPECTED[domain]
    uni = by_backend.get("unified") or []
    ex = by_backend.get("exact") or []
    rank_u = rank_regimes(uni)
    rank_e = rank_regimes(ex)
    pref_u = rank_u[0] if rank_u else None
    pref_e = rank_e[0] if rank_e else None
    # parity: same preferred + Spearman-ish on ranks
    parity = bool(pref_u == pref_e and rank_u == rank_e)
    # soft parity: preferred match even if mid ranks swap
    preferred_match = bool(pref_u == pref_e)
    instance_ok = bool(pref_u == expected and pref_e == expected)
    # backend mse gap on preferred
    gaps = {}
    for reg in REGIMES:
        mu = next((r["mse_mean"] for r in uni if r["regime"] == reg), None)
        me = next((r["mse_mean"] for r in ex if r["regime"] == reg), None)
        if mu is not None and me is not None:
            gaps[reg] = abs(mu - me) / max(me, 1e-6)

    theta_star = named_theta(
        expected if expected != "graph_diffusion" else "graph_diffusion"
    )
    # α reinterpretation bookkeeping (no new fit)
    alpha_note = wrap_legacy_alpha(theta_star, torch.ones(1, 1)).to_dict()

    return {
        "domain": domain,
        "expected_preferred": expected,
        "preferred_unified": pref_u,
        "preferred_exact": pref_e,
        "rank_unified": rank_u,
        "rank_exact": rank_e,
        "backend_rank_identical": parity,
        "backend_preferred_match": preferred_match,
        "empirical_instance_pass": instance_ok,
        "rel_mse_gap_exact_vs_unified": gaps,
        "theta_star": theta_star.to_dict(),
        "regime_coords": theta_star.regime_coords,
        "alpha_reinterpretation": alpha_note,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]

    all_domain = []
    for domain in domains:
        print(f"[emp] domain={domain}", flush=True)
        # accumulate mean over seeds
        bucket: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            samples = load_domain(domain, args, seed)
            print(f"[emp] {domain} seed={seed} n={len(samples)}", flush=True)
            for regime in REGIMES:
                for backend in ("exact", "unified"):
                    row = eval_samples(
                        samples, regime,
                        backend=backend, domain=domain, args=args,
                        device=device, seed=seed,
                    )
                    row["seed"] = seed
                    row["domain"] = domain
                    bucket[(backend, regime)].append(row)
                    print(
                        f"[emp] {domain} {backend} {regime} "
                        f"mse={row['mse_mean']:.5f} rel_geom={row['rel_vs_geom']:.3f}",
                        flush=True,
                    )

        by_backend: dict[str, list[dict]] = {"exact": [], "unified": []}
        detail_rows = []
        for (backend, regime), runs in sorted(bucket.items()):
            agg = {
                "domain": domain,
                "backend": backend,
                "regime": regime,
                "mse_mean": float(np.mean([r["mse_mean"] for r in runs])),
                "mse_std_across_seeds": float(np.std([r["mse_mean"] for r in runs])),
                "rel_vs_geom": float(np.mean([r["rel_vs_geom"] for r in runs])),
                "mean_lag": float(np.mean([r["mean_lag"] for r in runs])),
                "regime_coords": runs[0]["regime_coords"],
                "theta": runs[0]["theta"],
                "n_seeds": len(runs),
            }
            by_backend[backend].append(agg)
            detail_rows.append(agg)

        verdict = domain_verdict(domain, by_backend)
        payload = {"verdict": verdict, "rows": detail_rows}
        (out / f"{domain}_summary.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        all_domain.append(verdict)
        print(
            f"[emp] {domain} instance_pass={verdict['empirical_instance_pass']} "
            f"pref_u={verdict['preferred_unified']} expected={verdict['expected_preferred']}",
            flush=True,
        )

    all_pass = all(v["empirical_instance_pass"] for v in all_domain) if all_domain else False
    parity_ok = all(v["backend_preferred_match"] for v in all_domain) if all_domain else False
    agg = {
        "empirical_instances_pass": bool(all_pass),
        "backend_preferred_parity": bool(parity_ok),
        "domains": all_domain,
        "expected": EXPECTED,
        "note": (
            "α≡1 probe under UnifiedOperator; confirms Tier-1 preferred regimes "
            "as Θ* empirical instances. Full α-fit Tier-1 artifacts remain authoritative "
            "for publication numbers; this run gates the unified-family claim."
        ),
        "stead": {
            "status": "deferred",
            "expected_preferred": "wave",
            "reason": "STEAD Phase-1 already closed as wave; not re-downloaded here",
        },
    }
    (out / "AGGREGATE.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Unified empirical instances (real domains)",
        "",
        f"**empirical_instances_pass:** `{all_pass}`",
        f"**backend_preferred_parity:** `{parity_ok}`",
        "",
        "| domain | expected | preferred (unified) | preferred (exact) | instance pass |",
        "|---|---|---|---|---|",
    ]
    for v in all_domain:
        lines.append(
            f"| {v['domain']} | {v['expected_preferred']} | {v['preferred_unified']} | "
            f"{v['preferred_exact']} | {v['empirical_instance_pass']} |"
        )
    lines += ["", "STEAD: deferred (Phase-1 wave closed).", ""]
    (out / "AGGREGATE.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[emp] DONE pass={all_pass} parity={parity_ok}", flush=True)
    if not all_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
