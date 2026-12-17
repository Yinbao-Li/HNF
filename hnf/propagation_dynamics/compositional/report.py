# -*- coding: utf-8 -*-
"""Unified tables + model-selection gate for compositional experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


TABLE_COLS = (
    "dataset",
    "primitive_set",
    "gate",
    "n_mech",
    "learned_weights",
    "weight_cv_max",
    "val_mse",
    "test_mse",
    "geometry_delta",
    "max_removal_delta",
    "counterfactual_strength_span",
    "heldout_closure_pass",
    "heldout_rel_vs_uniform",
    "redundant",
    "identifiable",
    "claim_level",
)


def _fmt_weights(w: dict[str, float] | None) -> str:
    if not w:
        return ""
    return ";".join(f"{k}={v:.4f}" for k, v in sorted(w.items()))


def row_from_aggregate(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": r.get("dataset", "sst"),
        "primitive_set": "+".join(r.get("primitives") or []),
        "gate": r.get("gate", ""),
        "n_mech": int(r.get("n_mech", 0)),
        "learned_weights": _fmt_weights(r.get("weights_mean")),
        "weight_cv_max": r.get("weight_cv_max", ""),
        "val_mse": r.get("val_mse_mean", ""),
        "test_mse": r.get("test_mse_mean", ""),
        "geometry_delta": r.get("geometry_delta_mean", ""),
        "max_removal_delta": r.get("max_removal_delta_mean", ""),
        "counterfactual_strength_span": r.get("strength_span_mean", ""),
        "heldout_closure_pass": r.get("heldout_closure_pass", ""),
        "heldout_rel_vs_uniform": r.get("heldout_rel_vs_uniform", ""),
        "redundant": bool(r.get("redundant", False)),
        "identifiable": bool(r.get("identifiable", False)),
        "claim_level": r.get("claim_level", "none"),
    }


def write_unified_table(rows: Sequence[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = [row_from_aggregate(r) for r in rows]
    csv_path = out_dir / "UNIFIED_TABLE.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(TABLE_COLS))
        w.writeheader()
        for row in table:
            w.writerow(row)
    md_path = out_dir / "UNIFIED_TABLE.md"
    lines = [
        "| " + " | ".join(TABLE_COLS) + " |",
        "| " + " | ".join("---" for _ in TABLE_COLS) + " |",
    ]
    for row in table:
        cells = [str(row.get(c, "")) for c in TABLE_COLS]
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


def model_selection_verdict(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Science gate: do not claim multi-mech without stable gain + CF + closure.

    Returns a conservative verdict dict.
    """
    # Primary selection uses softmax (or single FixedGate); linear is gating ablation only
    def _primary(r: dict) -> bool:
        g = str(r.get("gate", ""))
        return g in {"softmax", "fixed", ""} or int(r.get("n_mech", 0)) == 1

    singles = [r for r in rows if int(r.get("n_mech", 0)) == 1 and _primary(r)]
    multis = [r for r in rows if int(r.get("n_mech", 0)) >= 2 and _primary(r)]
    if not singles:
        return {
            "multi_mechanism_supported": False,
            "reason": "no single-regime baseline",
            "preferred": None,
        }

    def key_mse(r: dict) -> float:
        v = r.get("test_mse_mean", r.get("val_mse_mean", float("inf")))
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("inf")

    best_single = min(singles, key=key_mse)
    # Prefer graph_diffusion single when present (SST Tier-1 baseline)
    gd = [r for r in singles if r.get("primitives") == ["graph_diffusion"]]
    baseline = gd[0] if gd else best_single
    base_mse = key_mse(baseline)

    candidates = []
    for r in multis:
        if r.get("redundant"):
            continue
        if not r.get("identifiable"):
            continue
        if not r.get("heldout_closure_pass"):
            continue
        mse = key_mse(r)
        # require ≥2% relative test improvement vs SST single baseline
        if not np.isfinite(mse) or not np.isfinite(base_mse) or base_mse <= 0:
            continue
        rel = (base_mse - mse) / base_mse
        rem = float(r.get("max_removal_delta_mean") or 0.0)
        wcv = float(r.get("weight_cv_max") or 99.0)
        geom = float(r.get("geometry_delta_mean") or 0.0)
        if rel >= 0.02 and rem > 0.0 and wcv < 0.5 and geom > 0.0:
            candidates.append({**r, "rel_vs_baseline": float(rel)})

    if not candidates:
        return {
            "multi_mechanism_supported": False,
            "reason": (
                "No multi-regime model beats single baseline with stable weights, "
                "positive removal effect, geometry sensitivity, and held-out "
                "reinjection closure. Retain single-regime; report non-identifiability."
            ),
            "preferred": {
                "primitives": baseline.get("primitives"),
                "test_mse": base_mse,
                "gate": baseline.get("gate"),
            },
            "baseline": "graph_diffusion" if gd else "best_single",
        }

    best = max(candidates, key=lambda r: float(r.get("rel_vs_baseline", 0.0)))
    return {
        "multi_mechanism_supported": True,
        "reason": "Stable test gain + removal CF + geometry CF + reinjection closure",
        "preferred": {
            "primitives": best.get("primitives"),
            "gate": best.get("gate"),
            "test_mse": key_mse(best),
            "rel_vs_baseline": best.get("rel_vs_baseline"),
            "weights": best.get("weights_mean"),
        },
        "baseline": {
            "primitives": baseline.get("primitives"),
            "test_mse": base_mse,
        },
    }


def assign_claim_levels(rows: list[dict[str, Any]], verdict: dict[str, Any]) -> None:
    pref = (verdict.get("preferred") or {}).get("primitives")
    multi_ok = bool(verdict.get("multi_mechanism_supported"))
    for r in rows:
        n = int(r.get("n_mech", 0))
        if r.get("redundant") or not r.get("identifiable", True):
            r["claim_level"] = "non_identifiable"
        elif n == 1 and r.get("primitives") == ["graph_diffusion"]:
            r["claim_level"] = "single_baseline"
        elif multi_ok and r.get("primitives") == pref:
            r["claim_level"] = "multi_supported"
        elif n >= 2:
            r["claim_level"] = "multi_not_supported"
        else:
            r["claim_level"] = "single_alt"


def write_aggregate(rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    verdict = model_selection_verdict(rows)
    assign_claim_levels(rows, verdict)
    write_unified_table(rows, out_dir)
    agg = {
        "n_configs": len(rows),
        "rows": rows,
        "verdict": verdict,
        "science_question": (
            "Can a real spatiotemporal system be decomposed into multiple "
            "identifiable, interpretable, reinjectable local physical primitives?"
        ),
        "answer": (
            "YES — with evidence listed in preferred"
            if verdict.get("multi_mechanism_supported")
            else "NO / NON-IDENTIFIABLE under this dictionary and budget — keep single-regime"
        ),
    }
    (out_dir / "AGGREGATE.json").write_text(
        json.dumps(agg, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "VERDICT.md").write_text(
        "\n".join(
            [
                "# Compositional mechanisms — SST Phase-1 verdict",
                "",
                f"**multi_mechanism_supported:** `{verdict.get('multi_mechanism_supported')}`",
                "",
                f"**Reason:** {verdict.get('reason')}",
                "",
                f"**Preferred:** `{json.dumps(verdict.get('preferred'), default=str)}`",
                "",
                f"**Answer:** {agg['answer']}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return agg
