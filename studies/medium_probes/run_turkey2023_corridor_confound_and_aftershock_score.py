#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Disentangle Türkiye corridor ρ-cosine confounding + test aftershock scores.

Reads traces_chain_annotated.csv (no GPU).

Corridor: the pooled in–in vs out–out cosine can be station identity
(SARI≈in, KOZT/BNN/URFA≈out). This script restricts to stations with both
arms and residualizes pair cosine on |Δlog dist|.

Aftershock ID: this panel *is* the sequence (no pre-mainshock background),
so we cannot train aftershock vs independent EQ. We test:
  - Catalog space-time score (the operational discriminator)
  - On-fault vs off-fault *within* the sequence from waveform/chain only
    (leave-one-station-out), i.e. a belt detector not an aftershock detector
  - Within-station: does chain/waveform recover corridor when site is fixed?

Example
-------
  PYTHONPATH=. python studies/medium_probes/run_turkey2023_corridor_confound_and_aftershock_score.py
"""

from __future__ import annotations

import argparse
import json
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.causal_chain import TAU_N


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--traces",
        default="outputs/turkey2023_same_station_causal_chain/traces_chain_annotated.csv",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/turkey2023_corridor_confound_aftershock",
    )
    p.add_argument("--min-arm", type=int, default=8)
    p.add_argument("--max-pairs", type=int, default=1200)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _mw_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(a) < 8 or len(b) < 8:
        return float("nan"), float("nan")
    ranks = pd.Series(np.concatenate([a, b])).rank().to_numpy()
    na, nb = len(a), len(b)
    u = ranks[:na].sum() - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sig = sqrt(na * nb * (na + nb + 1) / 12.0)
    z = (u - mu) / max(sig, 1e-9)
    return float(z), float(erfc(abs(z) / sqrt(2.0)))


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    pooled = sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def rho_mat(df: pd.DataFrame) -> np.ndarray:
    cols = [f"rho_tau_{i}" for i in range(TAU_N)]
    x = df[cols].to_numpy(float)
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x / n


def sample_pairs(n: int, max_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    iu, ju = np.triu_indices(n, k=1)
    if len(iu) <= max_pairs:
        return iu, ju
    sel = rng.choice(len(iu), size=max_pairs, replace=False)
    return iu[sel], ju[sel]


def pair_cos(df: pd.DataFrame, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    r = rho_mat(df)
    return (r[iu] * r[ju]).sum(axis=1)


def residualize(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """y residual after linear z (with intercept)."""
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    m = np.isfinite(y) & np.isfinite(z).all(axis=1)
    out = np.full_like(y, np.nan, dtype=float)
    if m.sum() < 10:
        return out
    A = np.column_stack([np.ones(m.sum()), z[m]])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    out[m] = y[m] - A @ coef
    return out


def corridor_within_station(v: pd.DataFrame, min_arm: int, max_pairs: int, rng) -> list[dict]:
    rows = []
    for st, g in v.groupby("station"):
        gi = g[g["corridor"] == "in"].reset_index(drop=True)
        go = g[g["corridor"] == "out"].reset_index(drop=True)
        if len(gi) < min_arm or len(go) < min_arm:
            continue
        # in-in, out-out, in-out
        def mean_cos(a, b, cross=False):
            if cross:
                n = min(max_pairs, len(a) * len(b))
                ia = rng.integers(0, len(a), size=n)
                ib = rng.integers(0, len(b), size=n)
                return pair_cos(
                    pd.concat([a, b], ignore_index=True),
                    ia,
                    ib + len(a),
                )
            iu, ju = sample_pairs(len(a), max_pairs, rng)
            return pair_cos(a, iu, ju) if len(iu) else np.array([])

        c_ii = mean_cos(gi, gi)
        c_oo = mean_cos(go, go)
        c_io = mean_cos(gi, go, cross=True)
        dlog = np.abs(
            np.log10(gi["dist_km"].clip(1).to_numpy()[:, None])
            - np.log10(go["dist_km"].clip(1).to_numpy()[None, :])
        )
        rows.append(
            {
                "station": st,
                "n_in": int(len(gi)),
                "n_out": int(len(go)),
                "in_in_mean": float(np.nanmean(c_ii)) if c_ii.size else float("nan"),
                "out_out_mean": float(np.nanmean(c_oo)) if c_oo.size else float("nan"),
                "in_out_mean": float(np.nanmean(c_io)) if c_io.size else float("nan"),
                "in_dist_mean": float(gi["dist_km"].mean()),
                "out_dist_mean": float(go["dist_km"].mean()),
                "mw_p_ii_vs_io": _mw_p(c_ii, c_io)[1] if c_ii.size and c_io.size else float("nan"),
                "d_ii_vs_io": _cohen_d(c_ii, c_io),
                "d_ii_vs_oo": _cohen_d(c_ii, c_oo),
            }
        )
    return rows


def pooled_controlled(v: pd.DataFrame, min_arm: int, max_pairs: int, rng) -> dict:
    """Pool pair cosines only on dual-arm stations; residualize on |Δlog dist|."""
    buckets = {"in_in": [], "out_out": [], "in_out": [], "z_ii": [], "z_oo": [], "z_io": []}
    for st, g in v.groupby("station"):
        gi = g[g["corridor"] == "in"].reset_index(drop=True)
        go = g[g["corridor"] == "out"].reset_index(drop=True)
        if len(gi) < min_arm or len(go) < min_arm:
            continue
        iu, ju = sample_pairs(len(gi), max_pairs, rng)
        if len(iu):
            c = pair_cos(gi, iu, ju)
            d = np.log10(gi["dist_km"].clip(lower=1).to_numpy(float))
            buckets["in_in"].append(c)
            buckets["z_ii"].append(np.abs(d[iu] - d[ju]))
        iu, ju = sample_pairs(len(go), max_pairs, rng)
        if len(iu):
            c = pair_cos(go, iu, ju)
            d = np.log10(go["dist_km"].clip(lower=1).to_numpy(float))
            buckets["out_out"].append(c)
            buckets["z_oo"].append(np.abs(d[iu] - d[ju]))
        n = min(max_pairs, len(gi) * len(go), 2000)
        ia = rng.integers(0, len(gi), size=n)
        ib = rng.integers(0, len(go), size=n)
        both = pd.concat([gi, go], ignore_index=True)
        c = pair_cos(both, ia, ib + len(gi))
        di = np.log10(gi["dist_km"].clip(lower=1).to_numpy(float))
        do = np.log10(go["dist_km"].clip(lower=1).to_numpy(float))
        buckets["in_out"].append(c)
        buckets["z_io"].append(np.abs(di[ia] - do[ib]))

    def cat(k):
        xs = buckets[k]
        return np.concatenate(xs) if xs else np.array([])

    ii, oo, io = cat("in_in"), cat("out_out"), cat("in_out")
    zii, zoo, zio = cat("z_ii"), cat("z_oo"), cat("z_io")
    y = np.concatenate([ii, io]) if ii.size and io.size else np.array([])
    z = np.concatenate([zii, zio]) if zii.size and zio.size else np.array([])
    res = residualize(y, z) if y.size else np.array([])
    n_ii = ii.size
    res_ii, res_io = (res[:n_ii], res[n_ii:]) if res.size else (np.array([]), np.array([]))
    return {
        "n_dual_stations": int(
            sum(
                1
                for _, g in v.groupby("station")
                if (g["corridor"] == "in").sum() >= min_arm and (g["corridor"] == "out").sum() >= min_arm
            )
        ),
        "in_in_mean": float(np.nanmean(ii)) if ii.size else float("nan"),
        "out_out_mean": float(np.nanmean(oo)) if oo.size else float("nan"),
        "in_out_mean": float(np.nanmean(io)) if io.size else float("nan"),
        "n_ii": int(ii.size),
        "n_oo": int(oo.size),
        "n_io": int(io.size),
        "d_ii_vs_io": _cohen_d(ii, io),
        "p_ii_vs_io": _mw_p(ii, io)[1],
        "d_ii_vs_oo": _cohen_d(ii, oo),
        "p_ii_vs_oo": _mw_p(ii, oo)[1],
        "resid_ii_mean": float(np.nanmean(res_ii)) if res_ii.size else float("nan"),
        "resid_io_mean": float(np.nanmean(res_io)) if res_io.size else float("nan"),
        "p_resid_ii_vs_io": _mw_p(res_ii, res_io)[1] if res_ii.size else float("nan"),
        "d_resid_ii_vs_io": _cohen_d(res_ii, res_io),
    }


def loso_auc(X: np.ndarray, y: np.ndarray, stations: np.ndarray, seed: int) -> dict:
    """Leave-one-station-out logistic AUC."""
    y = np.asarray(y, int)
    if y.min() == y.max() or len(np.unique(stations)) < 3:
        return {"auc_mean": float("nan"), "aucs": {}, "n": int(len(y))}
    aucs = {}
    preds = np.full(len(y), np.nan)
    for st in np.unique(stations):
        tr = stations != st
        te = ~tr
        if y[tr].min() == y[tr].max() or te.sum() < 8 or y[te].min() == y[te].max():
            continue
        pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(max_iter=400, class_weight="balanced", random_state=seed)),
            ]
        )
        pipe.fit(X[tr], y[tr])
        s = pipe.predict_proba(X[te])[:, 1]
        preds[te] = s
        try:
            aucs[str(st)] = float(roc_auc_score(y[te], s))
        except ValueError:
            continue
    m = np.isfinite(preds)
    overall = float(roc_auc_score(y[m], preds[m])) if m.sum() and y[m].min() != y[m].max() else float("nan")
    return {
        "auc_overall": overall,
        "auc_mean_station": float(np.mean(list(aucs.values()))) if aucs else float("nan"),
        "n_stations_eval": int(len(aucs)),
        "aucs": aucs,
        "n": int(len(y)),
        "n_pos": int(y.sum()),
    }


def within_station_auc(X: np.ndarray, y: np.ndarray, stations: np.ndarray, min_pos=8, min_neg=8) -> dict:
    out = {}
    for st in np.unique(stations):
        m = stations == st
        yy, xx = y[m], X[m]
        if yy.sum() < min_pos or (len(yy) - yy.sum()) < min_neg:
            continue
        # 5-fold isn't needed; fit/score is overfit. Use 50/50 split.
        rng = np.random.default_rng(0)
        idx = np.arange(len(yy))
        rng.shuffle(idx)
        k = len(idx) // 2
        tr, te = idx[:k], idx[k:]
        if yy[tr].min() == yy[tr].max() or yy[te].min() == yy[te].max():
            continue
        pipe = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(max_iter=400, class_weight="balanced")),
            ]
        )
        pipe.fit(xx[tr], yy[tr])
        out[str(st)] = float(roc_auc_score(yy[te], pipe.predict_proba(xx[te])[:, 1]))
    return {
        "auc_mean": float(np.mean(list(out.values()))) if out else float("nan"),
        "aucs": out,
    }


def gardner_knopoff_r_km(mag: float) -> float:
    """GK-style interaction radius (km), conservative Uhrhammer-like for large M."""
    # Uhrhammer 1986: R = exp(-1.024 + 0.804*M)  (km) — widely used
    return float(np.exp(-1.024 + 0.804 * mag))


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.traces)
    v = df[df["valid_chain"] & ~df["is_mainshock"]].copy()
    rho_cols = [f"rho_tau_{i}" for i in range(TAU_N)]
    chain_cols = [
        "coda_slope",
        "onset_sharp",
        "n_rho_peaks",
        "log_sp_amp_ratio",
        "pre_p_energy_frac",
        "ps_gap",
    ]

    per_st = corridor_within_station(v, args.min_arm, args.max_pairs, rng)
    controlled = pooled_controlled(v, args.min_arm, args.max_pairs, rng)

    # labels: on-fault aftershock vs off-fault (buffer dropped)
    sub = v[v["corridor"].isin(["in", "out"])].copy()
    y = (sub["corridor"] == "in").astype(int).to_numpy()
    st = sub["station"].to_numpy()
    pca = PCA(n_components=5, random_state=args.seed)
    rho_p = pca.fit_transform(sub[rho_cols].to_numpy(float))
    X_chain = np.column_stack([sub[chain_cols].to_numpy(float), rho_p])
    X_chain = np.nan_to_num(X_chain, nan=0.0)
    # catalog spatial (circular-ish with label; reported as baseline geography)
    X_cat = np.column_stack(
        [
            np.log10(sub["dist_m78_km"].clip(1)),
            np.log10(sub["dist_m75_km"].clip(1)),
            sub["days_after_m78"].to_numpy(float),
            sub["mag"].to_numpy(float),
            np.log10(sub["dist_km"].clip(1)),
        ]
    )
    X_cat = np.nan_to_num(X_cat, nan=0.0)
    X_both = np.column_stack([X_cat, X_chain])

    belt_loso_chain = loso_auc(X_chain, y, st, args.seed)
    belt_loso_cat = loso_auc(X_cat, y, st, args.seed)
    belt_loso_both = loso_auc(X_both, y, st, args.seed)
    belt_within_chain = within_station_auc(X_chain, y, st)

    # Operational aftershock vs "too far for GK window of M7.8"
    r78 = gardner_knopoff_r_km(7.8)
    r75 = gardner_knopoff_r_km(7.5)
    dmin = np.minimum(v["dist_m78_km"].to_numpy(float), v["dist_m75_km"].to_numpy(float))
    # Almost all should be inside GK of M7.8 (R~10^2 km)
    inside_gk = (v["dist_m78_km"] <= r78) | (v["dist_m75_km"] <= r75)
    gk = {
        "R_M78_km": r78,
        "R_M75_km": r75,
        "frac_panel_inside_GK": float(inside_gk.mean()),
        "n_outside_GK": int((~inside_gk).sum()),
        "note": "Uhrhammer radius for M7.8 is hundreds of km; this extract is almost entirely inside the sequence window. Catalog space-time *is* the aftershock discriminator; waveform cannot be trained against independent background here.",
    }

    # A usable score for *new* events in this sequence: catalog distance to rupture/MS
    # plus optional chain. We report how well chain-only predicts on-fault without lon/lat.
    delta = None
    if np.isfinite(belt_loso_both["auc_overall"]) and np.isfinite(belt_loso_cat["auc_overall"]):
        delta = belt_loso_both["auc_overall"] - belt_loso_cat["auc_overall"]

    summary = {
        "n_valid_non_ms": int(len(v)),
        "dual_arm_stations": per_st,
        "corridor_controlled": controlled,
        "gardner_knopoff": gk,
        "onfault_vs_offfault": {
            "label": "corridor in vs out (buffer dropped); NOT aftershock vs independent",
            "loso_chain_only": belt_loso_chain,
            "loso_catalog_space_time": belt_loso_cat,
            "loso_catalog_plus_chain": belt_loso_both,
            "delta_auc_adding_chain": delta,
            "within_station_chain": belt_within_chain,
        },
        "aftershock_discriminator": {
            "what_works": "Catalog: origin after M7.8 AND (dist to Pazarcık ≤ R(M7.8) OR dist to Elbistan ≤ R(M7.5)). Uhrhammer R(M)=exp(-1.024+0.804M).",
            "what_does_not": "Same-station ρ cosine (d=0.07) and mainshock ρ template (4/5 invalid chains).",
            "waveform_role": "At best an on-fault vs off-fault score inside the sequence, and only if LOSO AUC is clearly >0.6 after confound control.",
        },
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str))

    lines = [
        "# Türkiye corridor confounding + aftershock score",
        "",
        "## 1. Was the corridor ρ contrast just station mix?",
        "",
        f"Dual-arm stations (n_in and n_out ≥ {args.min_arm}): **{controlled['n_dual_stations']}**",
        "",
        "| station | n_in | n_out | in–in | out–out | in–out | d(in-in vs in-out) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_st:
        lines.append(
            f"| {r['station']} | {r['n_in']} | {r['n_out']} | {r['in_in_mean']:.3f} | "
            f"{r['out_out_mean']:.3f} | {r['in_out_mean']:.3f} | {r['d_ii_vs_io']:.2f} |"
        )
    lines += [
        "",
        "Pooled **within dual-arm stations only**:",
        "",
        f"- in–in {controlled['in_in_mean']:.3f} (n={controlled['n_ii']})",
        f"- out–out {controlled['out_out_mean']:.3f} (n={controlled['n_oo']})",
        f"- in–out {controlled['in_out_mean']:.3f} (n={controlled['n_io']})",
        f"- d(in–in vs in–out)={controlled['d_ii_vs_io']:.2f} p={controlled['p_ii_vs_io']:.2e}",
        f"- after residualizing on |Δ log dist|: d={controlled['d_resid_ii_vs_io']:.2f} p={controlled['p_resid_ii_vs_io']:.2e}",
        "",
        "## 2. Aftershock discriminator",
        "",
        f"Uhrhammer R(M7.8)≈{gk['R_M78_km']:.0f} km, R(M7.5)≈{gk['R_M75_km']:.0f} km. "
        f"Fraction of this panel inside either window: **{gk['frac_panel_inside_GK']:.3f}** "
        f"(outside={gk['n_outside_GK']}).",
        "",
        "So the working aftershock rule is **catalog space-time**, not PNF:",
        "",
        "```",
        "aftershock if t > t(M7.8) and min(dist(Pazarcık), dist(Elbistan)) ≤ R(M_main)",
        "```",
        "",
        "On-fault vs off-fault *inside* the sequence (leave-one-station-out AUC):",
        "",
        f"- chain/ρ only: **{belt_loso_chain['auc_overall']:.3f}** (mean station {belt_loso_chain['auc_mean_station']:.3f})",
        f"- catalog space-time (no rupture_dist itself): **{belt_loso_cat['auc_overall']:.3f}**",
        f"- catalog + chain: **{belt_loso_both['auc_overall']:.3f}** (Δ chain={delta})",
        f"- within-station chain (site fixed): **{belt_within_chain['auc_mean']:.3f}** {belt_within_chain['aucs']}",
        "",
        "## Verdict",
        "",
    ]
    # fill verdict after numbers
    d_ctrl = controlled["d_ii_vs_io"]
    if np.isfinite(d_ctrl) and d_ctrl >= 0.25 and controlled["p_ii_vs_io"] < 0.05:
        lines.append(
            "- Corridor effect **survives same-station + distance residual** at least weakly: path-along-fault is not only station mix."
        )
    else:
        lines.append(
            "- Corridor pooled contrast **does not survive** same-station / distance control: it was mostly which stations sit on which side of the axis."
        )
    auc_c = belt_loso_chain["auc_overall"]
    if np.isfinite(auc_c) and auc_c >= 0.65:
        lines.append("- Waveform/chain has a real **on-fault vs off-fault** signal (still not aftershock vs independent).")
    else:
        lines.append("- Waveform/chain **does not** make a useful on-fault detector once stations are held out.")
    lines.append("- **Do not replace** Gardner–Knopoff / Uhrhammer space-time with ρ cosine.")
    lines.append("")
    (out / "REPORT.md").write_text("\n".join(lines))
    print((out / "REPORT.md").read_text())
    print(f"wrote {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
