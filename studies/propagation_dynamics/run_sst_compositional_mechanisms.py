# -*- coding: utf-8 -*-
"""SST Phase-1: compositional mechanism identifiability.

Compares single / two / three-regime mixtures under a closed primitive
dictionary {graph_diffusion, instantaneous, diffusion, wave}.

Does NOT modify Tier-1/2/2.5 pipelines — parallel experiment only.

Science gate (not MSE SOTA):
  Claim a second mechanism only if stable test gain + removal CF +
  geometry CF + frozen reinjection closure + non-redundant Gram.

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_sst_compositional_mechanisms.py \\
    --max-windows 24 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/propagation_dynamics/sst_compositional_v1
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.propagation_dynamics.compositional.counterfactual import (
    removal_effects,
    strength_perturbations,
    wrong_geometry_effect,
)
from hnf.propagation_dynamics.compositional.mixture import MixtureOperator
from hnf.propagation_dynamics.compositional.redundancy import (
    drive_gram,
    mark_identifiability,
)
from hnf.propagation_dynamics.compositional.reinject import (
    eval_mse,
    fit_mixture,
    reinject_closure,
)
from hnf.propagation_dynamics.compositional.report import write_aggregate
from hnf.propagation_dynamics.sst_sensor_dataset import SSTSensorWindowDataset

# Closed dictionary (ablatable). graph_diffusion = SST Tier-1 / Tier-2.5 baseline.
DICT = ("graph_diffusion", "instantaneous", "diffusion", "wave")

# Matched-budget configs: singles → pairs with GD → triples with GD
CONFIGS: list[tuple[str, ...]] = [
    ("graph_diffusion",),
    ("instantaneous",),
    ("diffusion",),
    ("wave",),
    ("graph_diffusion", "instantaneous"),
    ("graph_diffusion", "diffusion"),
    ("graph_diffusion", "wave"),
    ("instantaneous", "wave"),
    ("graph_diffusion", "instantaneous", "wave"),
    ("graph_diffusion", "instantaneous", "diffusion"),
    ("graph_diffusion", "diffusion", "wave"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-windows", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=52)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--gates", type=str, default="softmax,linear")
    p.add_argument(
        "--configs",
        type=str,
        default="",
        help="Optional semicolon-separated primitive sets, e.g. "
        "'graph_diffusion;graph_diffusion+instantaneous'. Empty=full CONFIGS.",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/sst_compositional_v1",
    )
    p.add_argument("--quick", action="store_true", help="Tiny smoke: 1 seed, fewer windows/configs")
    return p.parse_args()


def _parse_configs(s: str) -> list[tuple[str, ...]]:
    if not s.strip():
        return list(CONFIGS)
    out = []
    for part in s.split(";"):
        names = tuple(x.strip() for x in part.replace(",", "+").split("+") if x.strip())
        if names:
            out.append(names)
    return out


def load_split(split: str, args: argparse.Namespace, seed: int) -> list[dict]:
    ds = SSTSensorWindowDataset(
        split=split,
        seq_len=args.seq_len,
        stride=args.stride,
        max_windows=args.max_windows,
        seed=seed,
    )
    return [ds[i] for i in range(len(ds))]


def _weight_cv(weight_runs: list[dict[str, float]], names: list[str]) -> dict[str, float]:
    out = {}
    for n in names:
        vals = np.asarray([float(w.get(n, float("nan"))) for w in weight_runs], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            out[n] = float("nan")
        else:
            m = float(np.mean(vals))
            out[n] = float(np.std(vals) / max(abs(m), 1e-6))
    return out


def run_one_config(
    primitives: tuple[str, ...],
    gate: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> dict:
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tag = "+".join(primitives) + f"__{gate}"
    cfg_dir = out_dir / tag
    cfg_dir.mkdir(parents=True, exist_ok=True)

    seed_rows = []
    weight_runs = []
    val_mses, test_mses = [], []
    geom_deltas, rem_deltas, strength_spans = [], [], []
    closure_flags, rel_unis = [], []
    gram_reports = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"[comp] {tag} seed={seed} fit…", flush=True)
        train = load_split("train", args, seed)
        val = load_split("val", args, seed)
        test = load_split("test", args, seed)

        model = MixtureOperator(primitives, gate_kind=gate, freeze_response=True).to(device)
        fit = fit_mixture(model, train, device, steps=args.steps, lr=args.lr, weight_l2=0.0)
        weights = fit["weights"]
        weight_runs.append(weights)

        val_mse = eval_mse(model, val, device)
        test_mse = eval_mse(model, test, device)
        val_mses.append(val_mse)
        test_mses.append(test_mse)

        # Counterfactuals on first val window (matched budget)
        s0 = val[0]
        x = s0["x"].to(device)
        dist = s0["dist_ij_km"].to(device)
        dt = s0["dt_sec"].to(device)
        rem = removal_effects(model, x, dist, dt)
        geom = wrong_geometry_effect(model, x, dist, dt, seed=seed)
        strength = strength_perturbations(model, x, dist, dt, factors=(0.0, 0.5, 2.0))
        gram = drive_gram(model, x, dist, dt)
        gram_reports.append(gram)

        rem_d = [v for k, v in rem.items() if k.endswith("_delta")]
        max_rem = float(max(rem_d)) if rem_d else 0.0
        rem_deltas.append(max_rem)
        geom_deltas.append(float(geom["wrong_geom_delta"]))
        s_vals = [v for k, v in strength.items() if k.endswith("_delta")]
        strength_spans.append(float(max(s_vals) - min(s_vals)) if s_vals else 0.0)

        # Reinjection: freeze fitted weights; evaluate on held-out val (no refit)
        closure = reinject_closure(model, val, device)
        closure_flags.append(bool(closure["heldout_closure_pass"]))
        rel_unis.append(float(closure["rel_vs_uniform"]))

        row = {
            "seed": seed,
            "primitives": list(primitives),
            "gate": gate,
            "weights": weights,
            "val_mse": val_mse,
            "test_mse": test_mse,
            "removal": rem,
            "geometry": geom,
            "strength": strength,
            "gram": {k: gram[k] for k in ("names", "redundant_pairs", "max_offdiag_abs_corr")},
            "reinjection": closure,
            "fit_history_tail": (fit.get("history") or [])[-1:],
        }
        seed_rows.append(row)
        (cfg_dir / f"seed_{seed}.json").write_text(
            json.dumps(row, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(
            f"[comp] {tag} seed={seed} val={val_mse:.5f} test={test_mse:.5f} "
            f"w={weights} closure={closure['heldout_closure_pass']}",
            flush=True,
        )

    wcv = _weight_cv(weight_runs, list(primitives))
    # aggregate Gram: any seed with redundant pair → flag
    redundant_pairs = []
    for g in gram_reports:
        for p in g.get("redundant_pairs") or []:
            if p not in redundant_pairs:
                redundant_pairs.append(p)
    gram_agg = {
        "redundant_pairs": redundant_pairs,
        "max_offdiag_abs_corr": float(
            np.mean([float(g.get("max_offdiag_abs_corr", 0.0)) for g in gram_reports])
        ),
    }
    id_mark = mark_identifiability(gram_agg, wcv)

    # Closure: majority of seeds
    closure_pass = bool(np.mean(closure_flags) >= 0.5) if closure_flags else False
    # Single-mech: closure always "pass" for table; multi needs real gate
    if len(primitives) == 1:
        closure_pass = True
        id_mark = {
            "identifiable": True,
            "redundant_pairs": [],
            "unstable_weights": [],
            "note": "single-regime baseline",
        }

    agg_row = {
        "dataset": "sst",
        "primitives": list(primitives),
        "gate": gate,
        "n_mech": len(primitives),
        "weights_mean": {
            n: float(np.mean([float(w.get(n, float("nan"))) for w in weight_runs]))
            for n in primitives
        },
        "weights_std": {
            n: float(np.std([float(w.get(n, float("nan"))) for w in weight_runs]))
            for n in primitives
        },
        "weight_cv": wcv,
        "weight_cv_max": float(np.nanmax(list(wcv.values()))) if wcv else float("nan"),
        "val_mse_mean": float(np.mean(val_mses)),
        "val_mse_std": float(np.std(val_mses)),
        "test_mse_mean": float(np.mean(test_mses)),
        "test_mse_std": float(np.std(test_mses)),
        "geometry_delta_mean": float(np.mean(geom_deltas)),
        "max_removal_delta_mean": float(np.mean(rem_deltas)),
        "strength_span_mean": float(np.mean(strength_spans)),
        "heldout_closure_pass": closure_pass,
        "heldout_rel_vs_uniform": float(np.mean(rel_unis)) if rel_unis else float("nan"),
        "redundant": bool(len(redundant_pairs) > 0),
        "identifiable": bool(id_mark.get("identifiable", False)),
        "identifiability_note": id_mark.get("note", ""),
        "seed_rows": seed_rows,
    }
    (cfg_dir / "summary.json").write_text(
        json.dumps({k: v for k, v in agg_row.items() if k != "seed_rows"}, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )
    return agg_row


def main() -> None:
    args = parse_args()
    if args.quick:
        args.max_windows = min(args.max_windows, 8)
        args.steps = min(args.steps, 40)
        args.seeds = args.seeds.split(",")[0]
        configs = [
            ("graph_diffusion",),
            ("graph_diffusion", "instantaneous"),
            ("graph_diffusion", "instantaneous", "wave"),
        ]
        gates = ["softmax"]
    else:
        configs = _parse_configs(args.configs)
        gates = [g.strip() for g in args.gates.split(",") if g.strip()]

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "max_windows": args.max_windows,
                "seq_len": args.seq_len,
                "stride": args.stride,
                "steps": args.steps,
                "lr": args.lr,
                "seeds": args.seeds,
                "gates": gates,
                "configs": ["+".join(c) for c in configs],
                "dictionary": list(DICT),
                "device": str(device),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    rows = []
    for prims in configs:
        for gate in gates:
            # n=1: FixedGate regardless of --gates label; run once under "softmax" tag
            if len(prims) == 1 and gate != gates[0]:
                continue
            # linear ablation: multi-mech that include graph_diffusion (SST baseline family)
            if gate == "linear" and (
                len(prims) < 2 or "graph_diffusion" not in prims
            ):
                continue
            row = run_one_config(prims, gate, args, device, out_dir)
            # strip heavy seed detail for aggregate table
            light = copy.deepcopy(row)
            light.pop("seed_rows", None)
            rows.append(light)

    agg = write_aggregate(rows, out_dir)
    print(
        f"[comp] DONE multi_supported={agg['verdict'].get('multi_mechanism_supported')} "
        f"answer={agg['answer']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
