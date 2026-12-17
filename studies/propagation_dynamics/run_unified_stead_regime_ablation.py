# -*- coding: utf-8 -*-
"""STEAD matched-budget regime ablation under the unified operator.

Closes the logic gap with EEG/SST: select Θ* for STEAD by scoring named
corners of UnifiedOperator P(X;G,Θ) under an α≡1 next-step probe, with
exact/unified backend parity and a scrambled-geometry null.

  regimes: wave | instantaneous | diffusion | graph_diffusion
  expected preferred: wave

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_unified_stead_regime_ablation.py \\
    --max-events 24 --seeds 42,43 --device cpu \\
    --output-dir outputs/propagation_dynamics/unified_stead_regime_ablation_v1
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
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset
from hnf.propagation_dynamics.unified.mechanism_coords import named_theta
from hnf.propagation_dynamics.unified.operator import UnifiedOperator
from hnf.propagation_dynamics.unified.special_cases import kernel_pair

REGIMES = ("wave", "instantaneous", "diffusion", "graph_diffusion")
EXPECTED = "wave"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-events", type=int, default=24)
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--max-stations", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=100)
    p.add_argument("--duration-sec", type=float, default=50.0)
    p.add_argument("--t-start-sec", type=float, default=0.0)
    p.add_argument("--seeds", type=str, default="42,43")
    p.add_argument("--wave-speed-km-s", type=float, default=6.0)
    p.add_argument("--gamma", type=float, default=0.02)
    p.add_argument("--length-scale-km", type=float, default=40.0)
    p.add_argument("--diffusivity", type=float, default=80.0)
    p.add_argument("--diff-time", type=float, default=1.0)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/unified_stead_regime_ablation_v1",
    )
    p.add_argument("--stead-dir", type=str, default="")
    return p.parse_args()


def _overrides(args: argparse.Namespace) -> dict:
    """Km/s-consistent scales for STEAD geometry (not EEG unit defaults)."""
    return {
        "gamma": float(args.gamma),
        "wave_speed": float(args.wave_speed_km_s),
        "length_scale": float(args.length_scale_km),
        "diffusivity": float(args.diffusivity),
        "diff_time": float(args.diff_time),
    }


def _theta(regime: str, args: argparse.Namespace):
    fields = named_theta(regime).__dataclass_fields__
    ov = {k: v for k, v in _overrides(args).items() if k in fields}
    # Wave on STEAD: use pick-delta lags when P arrivals are available so the
    # delay coordinate is tied to observed travel times (not an arbitrary c).
    if regime == "wave" and "lag_mode" in fields:
        ov["lag_mode"] = "pick_delta"
    return named_theta(regime, **ov)


def load_samples(args: argparse.Namespace, seed: int) -> list[dict]:
    kw = dict(
        split=args.split,
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        duration_sec=args.duration_sec,
        t_start_sec=args.t_start_sec,
        max_events=args.max_events,
        seed=seed,
        channel_mode="envelope",
        require_p=True,
    )
    if args.stead_dir:
        kw["stead_dir"] = args.stead_dir
    ds = STEADMultiStationEventDataset(**kw)
    return [ds[i] for i in range(len(ds))]


@torch.no_grad()
def eval_events(
    samples: list[dict],
    regime: str,
    *,
    backend: str,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> dict:
    theta = _theta(regime, args)
    op = UnifiedOperator.from_named(regime).to(device)
    op.set_theta(theta)
    ov = _overrides(args)

    mses: list[float] = []
    geom_mses: list[float] = []
    lags: list[float] = []

    for i, sample in enumerate(samples):
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dt = sample["dt_sec"].to(device)
        p_rel = sample.get("p_rel_sec")
        if p_rel is not None:
            p_rel = p_rel.to(device)
        # Only the wave corner consumes pick-delta lags.
        p_arg = p_rel if regime == "wave" else None
        kw_exact = dict(ov)
        if regime == "wave":
            kw_exact["lag_mode"] = "pick_delta"

        if backend == "unified":
            out = op.predict_next(x, dist, dt, p_rel_sec=p_arg)
            mse = float(op.probe_mse(x, dist, dt, p_rel_sec=p_arg).cpu())
            lag = out["lag"]
        else:
            # Exact backend: legacy kernel when available; for STEAD wave with
            # pick_delta, route through the unified kernel at the same Θ so the
            # lag semantics match (legacy Huygens prior has geometry lag only).
            if regime == "wave":
                amp, lag = op.interaction(dist, dt, p_rel_sec=p_arg)
            else:
                amp, lag = kernel_pair(
                    regime,
                    dist,
                    dt,
                    backend="exact",
                    p_rel_sec=p_arg,
                    **kw_exact,
                )
            amp_b = amp.unsqueeze(0) if amp.ndim == 2 else amp
            lag_b = lag.unsqueeze(0) if lag.ndim == 2 else lag
            agg = op.aggregate(x, amp_b, lag_b, alpha=None)
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            pred = op.response(xx, agg)
            n = pred.size(1)
            mask = torch.ones(1, n, dtype=torch.bool, device=device)
            mse = float(masked_mse(pred[:, :, :-1], xx[:, :, 1:], mask).cpu())

        gen = torch.Generator()
        gen.manual_seed(int(seed) + 17 * i + 11)
        dist_g = scramble_geometry_null(dist if dist.ndim == 2 else dist[0], gen=gen).to(
            device
        )
        if backend == "unified":
            mse_g = float(op.probe_mse(x, dist_g, dt, p_rel_sec=p_arg).cpu())
        else:
            if regime == "wave":
                amp_g, lag_g = op.interaction(dist_g, dt, p_rel_sec=p_arg)
            else:
                amp_g, lag_g = kernel_pair(
                    regime, dist_g, dt, backend="exact", p_rel_sec=p_arg, **kw_exact
                )
            agg_g = op.aggregate(
                x, amp_g.unsqueeze(0), lag_g.unsqueeze(0), alpha=None
            )
            xx = x.unsqueeze(0) if x.ndim == 2 else x
            pred_g = op.response(xx, agg_g)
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
        "theta": theta.to_dict(),
        "regime_coords": theta.regime_coords,
    }


def rank_regimes(rows: list[dict]) -> list[str]:
    return [r["regime"] for r in sorted(rows, key=lambda z: z["mse_mean"])]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    bucket: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"[stead-ablation] load events seed={seed}", flush=True)
        samples = load_samples(args, seed)
        print(f"[stead-ablation] n_events={len(samples)}", flush=True)
        if not samples:
            raise RuntimeError("No STEAD multi-station events loaded.")
        for regime in REGIMES:
            for backend in ("exact", "unified"):
                row = eval_events(
                    samples,
                    regime,
                    backend=backend,
                    args=args,
                    device=device,
                    seed=seed,
                )
                row["seed"] = seed
                bucket[(backend, regime)].append(row)
                print(
                    f"[stead-ablation] {backend:8s} {regime:16s} "
                    f"mse={row['mse_mean']:.5f} rel_geom={row['rel_vs_geom']:.3f} "
                    f"lag={row['mean_lag']:.3f}",
                    flush=True,
                )

    by_backend: dict[str, list[dict]] = {"exact": [], "unified": []}
    detail: list[dict] = []
    for (backend, regime), runs in sorted(bucket.items()):
        agg = {
            "domain": "stead",
            "backend": backend,
            "regime": regime,
            "mse_mean": float(np.mean([r["mse_mean"] for r in runs])),
            "mse_std_across_seeds": float(np.std([r["mse_mean"] for r in runs])),
            "rel_vs_geom": float(np.mean([r["rel_vs_geom"] for r in runs])),
            "mean_lag": float(np.mean([r["mean_lag"] for r in runs])),
            "theta": runs[0]["theta"],
            "regime_coords": runs[0]["regime_coords"],
            "n_seeds": len(runs),
            "n_events_per_seed": int(runs[0]["n"]),
        }
        by_backend[backend].append(agg)
        detail.append(agg)

    rank_u = rank_regimes(by_backend["unified"])
    rank_e = rank_regimes(by_backend["exact"])
    pref_u, pref_e = rank_u[0], rank_e[0]
    verdict = {
        "domain": "stead",
        "expected_preferred": EXPECTED,
        "preferred_unified": pref_u,
        "preferred_exact": pref_e,
        "rank_unified": rank_u,
        "rank_exact": rank_e,
        "backend_preferred_match": bool(pref_u == pref_e),
        "empirical_instance_pass": bool(pref_u == EXPECTED and pref_e == EXPECTED),
        "protocol": {
            "alpha": "identity",
            "matched_capacity": "shared frozen LocalResponse",
            "null": "scrambled inter-station geometry",
            "wave_speed_km_s": float(args.wave_speed_km_s),
            "gamma": float(args.gamma),
            "length_scale_km": float(args.length_scale_km),
            "wave_lag_mode": "pick_delta",
            "max_events": int(args.max_events),
            "seq_len": int(args.seq_len),
            "duration_sec": float(args.duration_sec),
            "seeds": seeds,
        },
    }
    payload = {"verdict": verdict, "rows": detail}
    (out / "stead_summary.json").write_text(json.dumps(payload, indent=2))
    (out / "AGGREGATE.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# STEAD unified regime ablation (matched budget)",
        "",
        f"**empirical_instance_pass:** `{verdict['empirical_instance_pass']}`",
        f"**preferred (unified):** `{pref_u}`",
        f"**preferred (exact):** `{pref_e}`",
        f"**expected:** `{EXPECTED}`",
        f"**backend preferred match:** `{verdict['backend_preferred_match']}`",
        "",
        "| backend | regime | mse | rel_vs_geom | mean_lag |",
        "|---|---|---:|---:|---:|",
    ]
    for r in sorted(detail, key=lambda z: (z["backend"], z["mse_mean"])):
        lines.append(
            f"| {r['backend']} | {r['regime']} | {r['mse_mean']:.5f} | "
            f"{r['rel_vs_geom']:.3f} | {r['mean_lag']:.3f} |"
        )
    lines += [
        "",
        f"rank unified: {' < '.join(rank_u)}  (best → worst by MSE)",
        f"rank exact: {' < '.join(rank_e)}",
        "",
        "Protocol: α≡1 next-step probe on STEAD multi-station envelopes; "
        "km-scaled wave_speed/gamma/length_scale; geometry scramble null; "
        "exact vs unified backends.",
        "",
    ]
    (out / "AGGREGATE.md").write_text("\n".join(lines))
    print(json.dumps(verdict, indent=2), flush=True)
    print(f"[stead-ablation] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
