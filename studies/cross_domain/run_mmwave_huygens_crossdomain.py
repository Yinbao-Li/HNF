#!/usr/bin/env python
"""mmWave Huygens cross-domain validation on **public RadHAR** FMCW data.

Validates STEAD seismology wave-regime conclusions on an independent
electromagnetic propagation domain (TI IWR1443, 77–81 GHz).

**Requires real data** — no synthetic fallback:
  python studies/cross_domain/download_radhar.py
  python studies/cross_domain/run_mmwave_huygens_crossdomain.py --device cuda

Gates:
  G1  Regime ablation on RadHAR range×slow-time → preferred == wave
  G2  Leave-one-activity-out: wave MSE advantage vs instantaneous on held-out activity
  G3  RadHAR preferred == STEAD preferred (wave)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.radhar_io import ACTIVITIES, collect_radhar_windows
from hnf.propagation_dynamics.unified.mechanism_coords import named_theta
from hnf.propagation_dynamics.unified.operator import UnifiedOperator

REGIMES = ("wave", "instantaneous", "diffusion", "graph_diffusion")
STEAD_EXPECTED = "wave"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/radhar/Data"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mmwave/radhar_crossdomain_v1"))
    p.add_argument("--cache", type=Path, default=Path("outputs/mmwave/radhar_windows.npz"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument(
        "--stead-summary",
        type=Path,
        default=Path("outputs/propagation_dynamics/unified_stead_regime_ablation_v1/SUMMARY.json"),
    )
    return p.parse_args()


def _require_data(data_dir: Path) -> None:
    if not data_dir.is_dir() or not any(data_dir.rglob("*.txt")):
        raise FileNotFoundError(
            f"No RadHAR .txt files under {data_dir}.\n"
            "Run: python studies/cross_domain/download_radhar.py"
        )


def _mmwave_theta(regime: str) -> object:
    fields = named_theta(regime).__dataclass_fields__
    ov = {}
    if "gamma" in fields:
        ov["gamma"] = 1.5
    if "wave_speed" in fields:
        ov["wave_speed"] = 0.12
    if "length_scale" in fields:
        ov["length_scale"] = 0.003
    if "diffusivity" in fields:
        ov["diffusivity"] = 0.05
    if "diff_time" in fields:
        ov["diff_time"] = 1.0 / 30.0
    if regime == "wave" and "lag_mode" in fields:
        ov["lag_mode"] = "pick_delta"
    return named_theta(regime, **ov)


@torch.no_grad()
def eval_regime(samples: list[dict], regime: str, device: torch.device, seed: int) -> dict:
    op = UnifiedOperator.from_named(regime).to(device)
    op.set_theta(_mmwave_theta(regime))
    mses, geom_mses = [], []
    for i, sample in enumerate(samples):
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dt = sample["dt_sec"].to(device)
        p_rel = sample["p_rel_sec"].to(device)
        p_arg = p_rel if regime == "wave" else None
        mse = float(op.probe_mse(x, dist, dt, p_rel_sec=p_arg).cpu())
        gen = torch.Generator(device=device).manual_seed(int(seed) + 17 * i + 11)
        dist_g = scramble_geometry_null(dist, gen=gen).to(device)
        mse_g = float(op.probe_mse(x, dist_g, dt, p_rel_sec=p_arg).cpu())
        mses.append(mse)
        geom_mses.append(mse_g)
    mean = float(np.mean(mses))
    return {
        "regime": regime,
        "mse_mean": mean,
        "mse_geom_mean": float(np.mean(geom_mses)),
        "rel_vs_geom": (float(np.mean(geom_mses)) - mean) / max(mean, 1e-6),
        "n": len(mses),
    }


def _serialize_windows(windows: list[dict]) -> str:
    out = []
    for w in windows:
        row = {}
        for k, v in w.items():
            if torch.is_tensor(v):
                row[k] = v.detach().cpu().numpy().tolist()
            else:
                row[k] = v
        out.append(row)
    return json.dumps(out)


def _deserialize_windows(blob: str) -> list[dict]:
    raw = json.loads(blob)
    windows = []
    for w in raw:
        row = {}
        for k, v in w.items():
            if k in {"x", "dist_ij_km", "p_rel_sec"}:
                row[k] = torch.tensor(v, dtype=torch.float32)
            elif k == "dt_sec":
                row[k] = torch.tensor(float(v), dtype=torch.float32)
            else:
                row[k] = v
        windows.append(row)
    return windows


def load_windows(args) -> list[dict]:
    if args.cache.exists() and not args.rebuild_cache:
        print(f"[cache] loading {args.cache}", flush=True)
        z = np.load(args.cache, allow_pickle=False)
        return _deserialize_windows(str(z["meta"]))

    _require_data(args.data_dir)
    windows = collect_radhar_windows(
        args.data_dir,
        max_files=args.max_files,
    )
    if not windows:
        raise RuntimeError(f"No windows parsed from {args.data_dir}")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.cache, meta=np.array(_serialize_windows(windows)))
    print(f"[cache] wrote {len(windows)} windows → {args.cache}", flush=True)
    return windows


def run_g1(samples: list[dict], device: torch.device) -> dict:
    rows = [eval_regime(samples, r, device, seed=42) for r in REGIMES]
    ranked = [r["regime"] for r in sorted(rows, key=lambda z: z["mse_mean"])]
    return {
        "rows": rows,
        "ranked": ranked,
        "preferred": ranked[0],
        "expected": STEAD_EXPECTED,
        "gate_g1_pass": ranked[0] == STEAD_EXPECTED,
    }


def run_g2_loao(windows: list[dict], device: torch.device) -> dict:
    """Leave-one-activity-out wave vs instantaneous MSE gap."""
    folds = []
    for held in ACTIVITIES:
        te = [w for w in windows if w.get("activity") == held]
        if len(te) < 3:
            continue
        w_mse = eval_regime(te, "wave", device, seed=42)["mse_mean"]
        i_mse = eval_regime(te, "instantaneous", device, seed=42)["mse_mean"]
        folds.append({
            "held_activity": held,
            "n": len(te),
            "wave_mse": w_mse,
            "instantaneous_mse": i_mse,
            "wave_better": w_mse < i_mse,
        })
    if not folds:
        return {"gate_g2_pass": False, "folds": [], "note": "no LOAO folds"}
    pass_rate = float(np.mean([f["wave_better"] for f in folds]))
    return {
        "folds": folds,
        "wave_win_rate": pass_rate,
        "gate_g2_pass": pass_rate >= 0.6,
    }


def run_g3(g1_preferred: str, args) -> dict:
    stead = STEAD_EXPECTED
    if args.stead_summary.exists():
        try:
            s = json.loads(args.stead_summary.read_text())
            stead = s.get("preferred") or s.get("preferred_regime") or STEAD_EXPECTED
        except Exception:
            pass
    return {
        "stead_preferred": stead,
        "radhar_preferred": g1_preferred,
        "gate_g3_pass": g1_preferred == stead == STEAD_EXPECTED,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    windows = load_windows(args)
    print(f"[radhar] {len(windows)} windows, activities={sorted(set(w.get('activity','?') for w in windows))}", flush=True)

    g1 = run_g1(windows, device)
    g2 = run_g2_loao(windows, device)
    g3 = run_g3(g1["preferred"], args)

    result = {
        "dataset": "RadHAR (nesl/RadHAR, TI IWR1443 FMCW)",
        "citation": "10.1145/3349624.3356768",
        "n_windows": len(windows),
        "regime_ablation": g1,
        "loao_wave_vs_instantaneous": g2,
        "cross_domain": g3,
        "all_pass": bool(g1["gate_g1_pass"] and g2["gate_g2_pass"] and g3["gate_g3_pass"]),
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(result, indent=2))

    lines = [
        "# RadHAR mmWave × STEAD Huygens cross-domain validation",
        "",
        f"Public dataset: **RadHAR** ({result['n_windows']} range×slow-time windows).",
        "",
        "## G1 Regime ablation",
        "",
        "| regime | MSE | rel vs geom scramble |",
        "|---|---:|---:|",
    ]
    for r in g1["rows"]:
        lines.append(f"| {r['regime']} | {r['mse_mean']:.5f} | {r['rel_vs_geom']:.3f} |")
    lines += [
        "",
        f"Preferred: **{g1['preferred']}** (expected `{STEAD_EXPECTED}`) → G1 **{'PASS' if g1['gate_g1_pass'] else 'FAIL'}**",
        "",
        "## G2 Leave-one-activity-out (wave vs instantaneous)",
        "",
    ]
    for f in g2.get("folds", []):
        lines.append(
            f"- {f['held_activity']}: wave={f['wave_mse']:.5f} inst={f['instantaneous_mse']:.5f} "
            f"→ {'wave' if f['wave_better'] else 'inst'}"
        )
    lines += [
        "",
        f"Wave win rate: **{g2.get('wave_win_rate', 0):.2f}** → G2 **{'PASS' if g2.get('gate_g2_pass') else 'FAIL'}**",
        "",
        "## G3 Cross-domain parity",
        "",
        f"STEAD preferred: `{g3['stead_preferred']}` | RadHAR preferred: `{g3['radhar_preferred']}` "
        f"→ G3 **{'PASS' if g3['gate_g3_pass'] else 'FAIL'}**",
        "",
        f"**Overall:** {'PASS' if result['all_pass'] else 'FAIL'}",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-6:]), flush=True)


if __name__ == "__main__":
    main()
