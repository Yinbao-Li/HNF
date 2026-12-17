# -*- coding: utf-8 -*-
"""Verify unified special cases recover legacy prior (amp, lag).

Compares backend=exact (legacy) vs backend=unified (Θ corner) and
legacy build_prior directly.

Example:
  PYTHONPATH=. python studies/propagation_dynamics/run_unified_special_case_verify.py \\
    --output-dir outputs/propagation_dynamics/unified_special_case_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.propagation_dynamics.priors import build_prior
from hnf.propagation_dynamics.unified.special_cases import kernel_pair


CASES = [
    {"name": "wave", "kwargs": {"gamma": 2.0, "wave_speed": 2.0}},
    {"name": "instantaneous", "kwargs": {"gamma": 2.0}},
    {"name": "diffusion", "kwargs": {"diffusivity": 0.05, "diff_time": 1.0}},
    {"name": "graph_diffusion", "kwargs": {"length_scale": 0.05}},
    {"name": "graph_diffusion", "kwargs": {"length_scale": 0.5}, "tag": "graph_diffusion_sst_ell0.5"},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/unified_special_case_v1",
    )
    return p.parse_args()


def _rand_geom(n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 2 - 1
    d = torch.cdist(xy, xy)
    dt = torch.tensor(1.0)
    return d, dt


def compare_pair(a, la, b, lb, atol, rtol) -> dict:
    amp_ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    lag_ok = bool(torch.equal(la, lb))
    return {
        "amp_allclose": amp_ok,
        "lag_equal": lag_ok,
        "amp_max_abs": float((a - b).abs().max().cpu()),
        "lag_max_abs": float((la.float() - lb.float()).abs().max().cpu()),
        "pass": bool(amp_ok and lag_ok),
    }


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dist, dt = _rand_geom(args.n, args.seed)

    rows = []
    all_exact_legacy = True
    all_unified_legacy = True
    for case in CASES:
        name = case["name"]
        kw = case["kwargs"]
        tag = case.get("tag", name)
        legacy = build_prior(name, **kw)
        amp_l, lag_l = legacy(dist, dt, None, p_rel_sec=None, lag_mode="geometry")

        amp_e, lag_e = kernel_pair(name, dist, dt, backend="exact", **kw)
        amp_u, lag_u = kernel_pair(name, dist, dt, backend="unified", **kw)

        exact_vs_legacy = compare_pair(amp_e, lag_e, amp_l, lag_l, args.atol, args.rtol)
        unified_vs_legacy = compare_pair(amp_u, lag_u, amp_l, lag_l, args.atol, args.rtol)
        all_exact_legacy = all_exact_legacy and exact_vs_legacy["pass"]
        all_unified_legacy = all_unified_legacy and unified_vs_legacy["pass"]

        row = {
            "tag": tag,
            "kind": name,
            "kwargs": kw,
            "exact_vs_legacy": exact_vs_legacy,
            "unified_vs_legacy": unified_vs_legacy,
        }
        rows.append(row)
        print(
            f"[verify] {tag}: exact={exact_vs_legacy['pass']} "
            f"unified={unified_vs_legacy['pass']} "
            f"amp_err={unified_vs_legacy['amp_max_abs']:.3e} "
            f"lag_err={unified_vs_legacy['lag_max_abs']:.3e}",
            flush=True,
        )

    agg = {
        "atol": args.atol,
        "rtol": args.rtol,
        "n": args.n,
        "exact_backend_recovers_legacy": bool(all_exact_legacy),
        "unified_corners_recover_legacy": bool(all_unified_legacy),
        "rows": rows,
        "note": (
            "exact backend MUST pass (Tier reproducibility). "
            "unified corners SHOULD pass; if not, continuous family is "
            "an approximation and special cases must stay on exact backend."
        ),
    }
    (out / "VERIFY.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    (out / "VERIFY.md").write_text(
        "\n".join(
            [
                "# Unified special-case verification",
                "",
                f"**exact recovers legacy:** `{all_exact_legacy}`",
                f"**unified corners recover legacy:** `{all_unified_legacy}`",
                "",
                "| tag | exact | unified | amp max abs (unified) |",
                "|---|---|---|---|",
                *[
                    f"| {r['tag']} | {r['exact_vs_legacy']['pass']} | "
                    f"{r['unified_vs_legacy']['pass']} | "
                    f"{r['unified_vs_legacy']['amp_max_abs']:.3e} |"
                    for r in rows
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"[verify] DONE exact={all_exact_legacy} unified_corners={all_unified_legacy}",
        flush=True,
    )
    if not all_exact_legacy:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
