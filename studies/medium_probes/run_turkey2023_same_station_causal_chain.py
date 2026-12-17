#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Türkiye 2023 KO: same-station causal-chain path fingerprint vs aftershocks.

Pre-registered local geology (grouping only; not post-hoc story):
  - Dual mainshocks: Pazarcık M7.8 (2023-02-06 01:17) and Elbistan M7.5 (10:24).
  - Aftershock zone ≈ EAF (Pazarcık–Çelikhan) + Çardak–Sürgü (second shock).
  - Path corridor: midpoint ≤15 km of those rupture axes; off ≥30 km (15–30 excluded).
    Thresholds copied from docs/medium_probes/TURKEY2023_HARDENING_PROTOCOL.md.
  - Time splits follow Omori: early ≤7 d after M7.8; late ≥30 d.

This panel is *already* the sequence (2023-02-06 → 05-01, M≥3). There is almost
no independent background seismicity here, so we do **not** test “aftershock vs
quiet-time background.” We test:

  H1  Same-station ρ(τ) cosine > cross-station  (path/site fingerprint exists)
  H2  Same-station, similar back-azimuth ρ cosine > orthogonal azimuth
      (path corridor, not just site)
  H3  Early–late same-station ρ cosine ≈ early–early  (path stable in time)
  H4  Source scalars (onset, S/P, mag) vary more over time than ρ shape
  H5  Mainshock traces: valid-chain rate; if valid, MS–aftershock ρ cosine

Falsify H1 → stop; do not claim aftershock identification.

Example
-------
  PYTHONPATH=. python studies/medium_probes/run_turkey2023_same_station_causal_chain.py \\
    --device cuda --checkpoint outputs/run28/28_ms_fresnel_phys_80ep_local/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import erfc, sqrt
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.causal_chain import (
    TAU_N,
    causal_chain_features,
    has_valid_chain,
)
from common.analyze_structure_residual_anomalies import (
    _densify_line,
    fault_point_cloud,
    nearest_fault_km,
)
from common.analyze_stead_picking import load_model
from common.expand_shape_labels_regional import observables_from_batch
from studies.medium_probes.label_turkey2023_shape import ExternalPanelDataset

# EMSC origins in the KO catalog (also USGS-consistent to ~0.1°).
MS_PAZARCIK = dict(time="2023-02-06T01:17:36.100000", mag=7.8, lat=37.17, lon=37.08, name="pazarcik_M78")
MS_ELBISTAN = dict(time="2023-02-06T10:24:49.600000", mag=7.5, lat=38.11, lon=37.24, name="elbistan_M75")
T0 = pd.Timestamp(MS_PAZARCIK["time"])

# Schematic rupture axes from published sequence geography (not GEM names:
# gem_faults_anatolia.geojson only carries catalog_name=EMME).
EAF_PAZARCIK_XY = np.array(
    [  # lon, lat
        [36.20, 36.15],
        [36.55, 36.65],
        [36.85, 37.15],
        [37.08, 37.17],
        [37.50, 37.55],
        [37.90, 37.85],
        [38.15, 38.05],
        [38.50, 38.30],
    ],
    dtype=float,
)
CARDAK_SURGU_XY = np.array(
    [
        [36.45, 38.08],
        [36.85, 38.12],
        [37.20, 38.11],
        [37.55, 38.08],
        [37.95, 38.02],
        [38.25, 37.95],
    ],
    dtype=float,
)

NEAR_KM = 15.0
FAR_KM = 30.0
EARLY_DAYS = 7.0
LATE_DAYS = 30.0
AZ_SIM_DEG = 30.0
AZ_ORTH_DEG = 60.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", default="data/turkey2023_ko")
    p.add_argument(
        "--checkpoint",
        default="outputs/run28/28_ms_fresnel_phys_80ep_local/best.pt",
    )
    p.add_argument("--gem-geojson", default="assets/geo/gem_faults_anatolia.geojson")
    p.add_argument("--output-dir", default="outputs/turkey2023_same_station_causal_chain")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=800)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--max-pairs-per-station", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-extract", action="store_true", help="Reuse traces_chain.csv")
    return p.parse_args()


def _haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    r = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, (np.asarray(lon1), np.asarray(lat1), np.asarray(lon2), np.asarray(lat2)))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _bearing_deg(lon1, lat1, lon2, lat2) -> np.ndarray:
    lon1, lat1, lon2, lat2 = map(np.radians, (np.asarray(lon1), np.asarray(lat1), np.asarray(lon2), np.asarray(lat2)))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def _angdiff(a, b) -> np.ndarray:
    d = np.abs(np.asarray(a) - np.asarray(b)) % 360.0
    return np.minimum(d, 360.0 - d)


def _mw_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(a) < 8 or len(b) < 8:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    ranks = pd.Series(allv).rank().to_numpy()
    ra = ranks[: len(a)].sum()
    na, nb = len(a), len(b)
    u = ra - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sig = sqrt(na * nb * (na + nb + 1) / 12.0)
    z = (u - mu) / max(sig, 1e-9)
    p = float(erfc(abs(z) / sqrt(2.0)))
    return float(z), p


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(a) < 8 or len(b) < 8:
        return float("nan")
    pooled = sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (an * bn).sum(axis=1)


def load_gem_xy(path: Path) -> np.ndarray:
    raw = json.loads(path.read_text())
    lines = []
    for feat in raw.get("features", []):
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        gtype = geom.get("type")
        if coords is None:
            continue
        if gtype == "LineString":
            lines.append(np.asarray(coords, float)[:, :2])
        elif gtype == "MultiLineString":
            for ln in coords:
                lines.append(np.asarray(ln, float)[:, :2])
    return fault_point_cloud(lines, step_km=3.0) if lines else np.zeros((0, 2))


def extract_chains(args: argparse.Namespace, out: Path) -> pd.DataFrame:
    panel = Path(args.panel_dir)
    meta = pd.read_csv(panel / "panel_downloaded.csv")
    if "status" in meta.columns:
        meta = meta[meta["status"].isin(["ok", "cached"])].copy()
    h5_path = panel / "waveforms.hdf5"
    with h5py.File(h5_path, "r") as h5:
        keys = set(h5["data"].keys())
    meta = meta[meta["trace_name"].astype(str).isin(keys)].reset_index(drop=True)
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        alt = Path("outputs/run28/28_ms_fresnel_phys_50ep_local/best.pt")
        if alt.is_file():
            ckpt = alt
            args.checkpoint = str(alt)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, _ = load_model(ckpt, device)
    model.eval()
    ds = ExternalPanelDataset(meta, h5_path, args.seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["x"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            out_m = model(x, t)
            idxs = batch["idx"].cpu().numpy().tolist()
            for j, idx in enumerate(idxs):
                r = meta.iloc[int(idx)]
                obs = observables_from_batch(
                    out_m, x, j, window_sec=60.0, pick_threshold=args.pick_threshold
                )
                rec = {
                    "trace_name": str(r["trace_name"]),
                    "station": str(r["station"]),
                    "site": str(r.get("site", r["station"])),
                    "mag": float(r["mag"]) if pd.notna(r["mag"]) else float("nan"),
                    "src_lat": float(r["src_lat"]),
                    "src_lon": float(r["src_lon"]),
                    "rcv_lat": float(r["rcv_lat"]),
                    "rcv_lon": float(r["rcv_lon"]),
                    "depth_km": float(r["depth_km"]) if pd.notna(r["depth_km"]) else float("nan"),
                    "dist_km": float(r["dist_km"]),
                    "origin_time": str(r["origin_time"]),
                    "valid_chain": bool(has_valid_chain(obs)),
                    "ps_gap": float(obs.ps_gap_sec),
                    "det": float(obs.det),
                }
                if has_valid_chain(obs):
                    feat = causal_chain_features(obs)
                    rec.update(
                        {
                            "coda_slope": feat["coda_slope"],
                            "onset_sharp": feat["onset_sharp"],
                            "n_rho_peaks": feat["n_rho_peaks"],
                            "log_sp_amp_ratio": feat["log_sp_amp_ratio"],
                            "pre_p_energy_frac": feat["pre_p_energy_frac"],
                        }
                    )
                    for i in range(TAU_N):
                        rec[f"rho_tau_{i}"] = feat[f"rho_tau_{i}"]
                rows.append(rec)
            if (bi + 1) % 25 == 0:
                print(
                    f"[ko-chain] batch {bi+1}/{len(loader)} n={len(rows)} "
                    f"({len(rows) / max(time.time() - t0, 1e-6):.1f} tr/s)",
                    flush=True,
                )
    ds.close()
    df = pd.DataFrame(rows)
    df.to_csv(out / "traces_chain.csv", index=False)
    print(f"[ko-chain] extracted {len(df)} valid={int(df.valid_chain.sum())}", flush=True)
    return df


def annotate_geology(df: pd.DataFrame, gem_path: Path) -> pd.DataFrame:
    df = df.copy()
    df["origin_ts"] = pd.to_datetime(df["origin_time"], utc=True, errors="coerce")
    t0 = pd.Timestamp(MS_PAZARCIK["time"], tz="UTC")
    df["days_after_m78"] = (df["origin_ts"] - t0).dt.total_seconds() / 86400.0
    df["is_mainshock"] = df["mag"] >= 7.0
    df["is_aftershock"] = (~df["is_mainshock"]) & (df["days_after_m78"] >= 0)
    df["time_bin"] = np.where(
        df["days_after_m78"] <= EARLY_DAYS,
        "early",
        np.where(df["days_after_m78"] >= LATE_DAYS, "late", "mid"),
    )
    df["mid_lon"] = 0.5 * (df["src_lon"] + df["rcv_lon"])
    df["mid_lat"] = 0.5 * (df["src_lat"] + df["rcv_lat"])
    rupture_xy = fault_point_cloud(
        [_densify_line(EAF_PAZARCIK_XY, 2.0), _densify_line(CARDAK_SURGU_XY, 2.0)],
        step_km=2.0,
    )
    df["rupture_dist_km"] = nearest_fault_km(
        df["mid_lon"].to_numpy(float), df["mid_lat"].to_numpy(float), rupture_xy
    )
    df["corridor"] = np.where(
        df["rupture_dist_km"] <= NEAR_KM,
        "in",
        np.where(df["rupture_dist_km"] >= FAR_KM, "out", "buffer"),
    )
    df["az_deg"] = _bearing_deg(df["rcv_lon"], df["rcv_lat"], df["src_lon"], df["src_lat"])
    df["dist_m78_km"] = _haversine_km(df["src_lon"], df["src_lat"], MS_PAZARCIK["lon"], MS_PAZARCIK["lat"])
    df["dist_m75_km"] = _haversine_km(df["src_lon"], df["src_lat"], MS_ELBISTAN["lon"], MS_ELBISTAN["lat"])
    if gem_path.is_file():
        gem_xy = load_gem_xy(gem_path)
        df["gem_fault_km"] = nearest_fault_km(
            df["mid_lon"].to_numpy(float), df["mid_lat"].to_numpy(float), gem_xy
        )
    else:
        df["gem_fault_km"] = np.nan
    return df


def rho_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [f"rho_tau_{i}" for i in range(TAU_N)]
    return df[cols].to_numpy(dtype=float)


def sample_pairs(n: int, max_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    # all pairs if small
    iu, ju = np.triu_indices(n, k=1)
    if len(iu) <= max_pairs:
        return iu, ju
    sel = rng.choice(len(iu), size=max_pairs, replace=False)
    return iu[sel], ju[sel]


def pair_block(df_sub: pd.DataFrame, iu: np.ndarray, ju: np.ndarray) -> dict[str, np.ndarray]:
    rho = rho_matrix(df_sub)
    sim = _cosine_rows(rho[iu], rho[ju])
    az = _angdiff(df_sub["az_deg"].to_numpy(float)[iu], df_sub["az_deg"].to_numpy(float)[ju])
    tb_i = df_sub["time_bin"].to_numpy()[iu]
    tb_j = df_sub["time_bin"].to_numpy()[ju]
    return {
        "rho_cos": sim,
        "az_diff": az,
        "onset_absdiff": np.abs(
            df_sub["onset_sharp"].to_numpy(float)[iu] - df_sub["onset_sharp"].to_numpy(float)[ju]
        ),
        "coda_absdiff": np.abs(
            df_sub["coda_slope"].to_numpy(float)[iu] - df_sub["coda_slope"].to_numpy(float)[ju]
        ),
        "mag_absdiff": np.abs(df_sub["mag"].to_numpy(float)[iu] - df_sub["mag"].to_numpy(float)[ju]),
        "same_early": (tb_i == "early") & (tb_j == "early"),
        "early_late": ((tb_i == "early") & (tb_j == "late")) | ((tb_i == "late") & (tb_j == "early")),
        "same_late": (tb_i == "late") & (tb_j == "late"),
        "az_sim": az <= AZ_SIM_DEG,
        "az_orth": az >= AZ_ORTH_DEG,
    }


def analyze(df: pd.DataFrame, args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.seed)
    valid = df[df["valid_chain"]].copy()
    same_rho, cross_rho = [], []
    az_sim_rho, az_orth_rho = [], []
    early_early, early_late = [], []
    onset_d, coda_d = [], []
    per_station = []

    stations = valid.groupby("station").size()
    keep_st = stations[stations >= 20].index.tolist()
    # cross-station: sample events from two different stations
    for st, g in valid[valid["station"].isin(keep_st)].groupby("station"):
        g = g.reset_index(drop=True)
        iu, ju = sample_pairs(len(g), args.max_pairs_per_station, rng)
        if len(iu) == 0:
            continue
        blk = pair_block(g, iu, ju)
        same_rho.append(blk["rho_cos"])
        az_sim_rho.append(blk["rho_cos"][blk["az_sim"]])
        az_orth_rho.append(blk["rho_cos"][blk["az_orth"]])
        early_early.append(blk["rho_cos"][blk["same_early"]])
        early_late.append(blk["rho_cos"][blk["early_late"]])
        onset_d.append(blk["onset_absdiff"])
        coda_d.append(blk["coda_absdiff"])
        per_station.append(
            {
                "station": st,
                "n_valid": int(len(g)),
                "n_pairs": int(len(iu)),
                "rho_cos_mean": float(np.nanmean(blk["rho_cos"])),
                "frac_corridor_in": float((g["corridor"] == "in").mean()),
                "n_in": int((g["corridor"] == "in").sum()),
                "n_out": int((g["corridor"] == "out").sum()),
            }
        )

    # cross-station pairs: match count roughly
    vs = valid[valid["station"].isin(keep_st)].reset_index(drop=True)
    n_cross = min(8000, max(500, int(np.sum([len(x) for x in same_rho]))))
    i = rng.integers(0, len(vs), size=n_cross * 3)
    j = rng.integers(0, len(vs), size=n_cross * 3)
    mask = vs.loc[i, "station"].to_numpy() != vs.loc[j, "station"].to_numpy()
    i, j = i[mask][:n_cross], j[mask][:n_cross]
    cross_rho = _cosine_rows(rho_matrix(vs.iloc[i]), rho_matrix(vs.iloc[j]))

    def cat(xs):
        xs = [np.asarray(x, float) for x in xs if len(x)]
        return np.concatenate(xs) if xs else np.array([])

    same = cat(same_rho)
    azs, azo = cat(az_sim_rho), cat(az_orth_rho)
    ee, el = cat(early_early), cat(early_late)
    z1, p1 = _mw_p(same, cross_rho)
    z2, p2 = _mw_p(azs, azo)
    z3, p3 = _mw_p(ee, el)

    # H4: within-station std of rho-cos (path) vs onset (source) — compare CV via paired diffs
    onset_abs = cat(onset_d)
    # normalize: rho cosine high = similar; onset absdiff high = dissimilar
    h4 = {
        "same_station_rho_cos_mean": float(np.nanmean(same)) if same.size else float("nan"),
        "same_station_onset_absdiff_mean": float(np.nanmean(onset_abs)) if onset_abs.size else float("nan"),
        "note": "ρ cosine near 1 = path-stable; large onset |Δ| = source-variable. Not on the same scale; compare tests H1–H3.",
    }

    # corridor within station: mean rho cosine of in-in vs out-out if both arms exist
    in_in, out_out = [], []
    for st, g in valid[valid["station"].isin(keep_st)].groupby("station"):
        gi = g[g["corridor"] == "in"].reset_index(drop=True)
        go = g[g["corridor"] == "out"].reset_index(drop=True)
        if len(gi) >= 8:
            iu, ju = sample_pairs(len(gi), 800, rng)
            if len(iu):
                in_in.append(_cosine_rows(rho_matrix(gi)[iu], rho_matrix(gi)[ju]))
        if len(go) >= 8:
            iu, ju = sample_pairs(len(go), 800, rng)
            if len(iu):
                out_out.append(_cosine_rows(rho_matrix(go)[iu], rho_matrix(go)[ju]))
    ii, oo = cat(in_in), cat(out_out)
    zc, pc = _mw_p(ii, oo)

    # mainshocks
    ms = df[df["is_mainshock"]]
    ms_valid = valid[valid["is_mainshock"]]
    ms_rows = []
    for _, mrow in ms.iterrows():
        st = mrow["station"]
        aft = valid[(valid["station"] == st) & (valid["is_aftershock"])]
        rec = {
            "trace_name": mrow["trace_name"],
            "station": st,
            "mag": float(mrow["mag"]),
            "valid_chain": bool(mrow["valid_chain"]),
            "n_aftershocks_same_station": int(len(aft)),
        }
        if mrow["valid_chain"] and len(aft) >= 5:
            rho_m = rho_matrix(valid[valid["trace_name"] == mrow["trace_name"]])
            rec["ms_aftershock_rho_cos_mean"] = float(
                _cosine_rows(np.repeat(rho_m, len(aft), axis=0), rho_matrix(aft)).mean()
            )
        else:
            rec["ms_aftershock_rho_cos_mean"] = float("nan")
            rec["fail_note"] = "no valid P→S chain (clipping / emergent / missed picks) — expected for M7 near-field"
        ms_rows.append(rec)

    h1_pass = bool(np.isfinite(p1) and p1 < 0.05 and np.nanmean(same) > np.nanmean(cross_rho))
    h2_pass = bool(np.isfinite(p2) and p2 < 0.05 and azs.size and azo.size and np.nanmean(azs) > np.nanmean(azo))
    h3_pass = bool(
        ee.size
        and el.size
        and (
            abs(float(np.nanmean(ee) - np.nanmean(el))) < 0.05
            or (np.isfinite(p3) and p3 >= 0.05)
        )
    )
    # H3 intended: early-late NOT much worse than early-early. Pass if mean drop < 0.05 or MW not significant.

    return {
        "preregister": {
            "mainshocks": [MS_PAZARCIK, MS_ELBISTAN],
            "corridor_km": [NEAR_KM, FAR_KM],
            "early_days": EARLY_DAYS,
            "late_days": LATE_DAYS,
            "az_sim_deg": AZ_SIM_DEG,
            "az_orth_deg": AZ_ORTH_DEG,
            "geology_use": "grouping / stratification only; GEM EMME unnamed so rupture axes are schematic EAF+Çardak polylines",
        },
        "n_traces": int(len(df)),
        "n_valid_chain": int(len(valid)),
        "n_stations_ge20": int(len(keep_st)),
        "stations": keep_st,
        "corridor_counts": valid["corridor"].value_counts().to_dict(),
        "time_bin_counts": valid["time_bin"].value_counts().to_dict(),
        "H1_same_vs_cross_station": {
            "same_mean": float(np.nanmean(same)) if same.size else float("nan"),
            "cross_mean": float(np.nanmean(cross_rho)) if len(cross_rho) else float("nan"),
            "n_same_pairs": int(same.size),
            "n_cross_pairs": int(len(cross_rho)),
            "cohen_d": _cohen_d(same, cross_rho),
            "mw_z": z1,
            "mw_p": p1,
            "pass": h1_pass,
        },
        "H2_azimuth_within_station": {
            "similar_az_mean": float(np.nanmean(azs)) if azs.size else float("nan"),
            "orthogonal_az_mean": float(np.nanmean(azo)) if azo.size else float("nan"),
            "n_sim": int(azs.size),
            "n_orth": int(azo.size),
            "cohen_d": _cohen_d(azs, azo),
            "mw_z": z2,
            "mw_p": p2,
            "pass": h2_pass,
        },
        "H3_path_time_stability": {
            "early_early_mean": float(np.nanmean(ee)) if ee.size else float("nan"),
            "early_late_mean": float(np.nanmean(el)) if el.size else float("nan"),
            "n_ee": int(ee.size),
            "n_el": int(el.size),
            "mean_drop": float(np.nanmean(ee) - np.nanmean(el)) if ee.size and el.size else float("nan"),
            "mw_p": p3,
            "pass": h3_pass,
        },
        "H4_source_vs_path": h4,
        "corridor_in_vs_out_pair_cosine": {
            "in_in_mean": float(np.nanmean(ii)) if ii.size else float("nan"),
            "out_out_mean": float(np.nanmean(oo)) if oo.size else float("nan"),
            "n_in_pairs": int(ii.size),
            "n_out_pairs": int(oo.size),
            "mw_p": pc,
        },
        "mainshocks": ms_rows,
        "mainshock_valid_chain_rate": float(ms["valid_chain"].mean()) if len(ms) else float("nan"),
        "per_station": per_station,
        "verdict": (
            "H1 holds: same-station path fingerprint exists; aftershock ID is a *candidate* given H3."
            if h1_pass
            else "H1 fails: ρ(τ) is not a same-station path fingerprint on this KO panel — do not claim aftershock linkage."
        ),
    }


def write_report(out: Path, rep: dict) -> None:
    h1, h2, h3 = rep["H1_same_vs_cross_station"], rep["H2_azimuth_within_station"], rep["H3_path_time_stability"]
    lines = [
        "# Türkiye 2023 KO — same-station causal chain (path fingerprint)",
        "",
        "Local belt knowledge is used **only as pre-registered strata** (EAF + Çardak axes, dual mainshocks, Omori windows), not to retune facies or invent structure maps.",
        "",
        "## Pre-registration",
        "",
        f"- Pazarcık M7.8 {MS_PAZARCIK['time']} ({MS_PAZARCIK['lat']},{MS_PAZARCIK['lon']})",
        f"- Elbistan M7.5 {MS_ELBISTAN['time']} ({MS_ELBISTAN['lat']},{MS_ELBISTAN['lon']})",
        f"- Corridor: path midpoint ≤{NEAR_KM} km of schematic rupture axes; off ≥{FAR_KM} km.",
        "- Panel is the sequence itself (no quiet-time background control).",
        "",
        f"n traces={rep['n_traces']}, valid P→S chain={rep['n_valid_chain']}, stations with ≥20 valid={rep['n_stations_ge20']}",
        "",
        "## Hypotheses",
        "",
        f"| test | mean A | mean B | d | p | pass |",
        f"|---|---:|---:|---:|---:|:---:|",
        f"| H1 same-station vs cross-station ρ cosine | {h1['same_mean']:.3f} | {h1['cross_mean']:.3f} | {h1['cohen_d']:.2f} | {h1['mw_p']:.2e} | {h1['pass']} |",
        f"| H2 similar vs orthogonal azimuth (within station) | {h2['similar_az_mean']:.3f} | {h2['orthogonal_az_mean']:.3f} | {h2['cohen_d']:.2f} | {h2['mw_p']:.2e} | {h2['pass']} |",
        f"| H3 early–early vs early–late ρ cosine | {h3['early_early_mean']:.3f} | {h3['early_late_mean']:.3f} | drop={h3['mean_drop']:.3f} | {h3['mw_p']:.2e} | {h3['pass']} |",
        "",
        f"**Verdict:** {rep['verdict']}",
        "",
        "## Mainshocks",
        "",
        f"Valid-chain rate on M≥7 traces: {rep['mainshock_valid_chain_rate']}",
        "",
    ]
    for m in rep["mainshocks"]:
        lines.append(
            f"- `{m['trace_name']}` M{m['mag']} {m['station']} valid={m['valid_chain']} "
            f"n_aft={m['n_aftershocks_same_station']} "
            f"ρ-cos vs aft={m.get('ms_aftershock_rho_cos_mean', float('nan'))} "
            f"{m.get('fail_note','')}"
        )
    cor = rep["corridor_in_vs_out_pair_cosine"]
    lines += [
        "",
        "## Corridor (EAF+Çardak midpoint)",
        "",
        f"in–in pair ρ cosine={cor['in_in_mean']:.3f} (n={cor['n_in_pairs']}); "
        f"out–out={cor['out_out_mean']:.3f} (n={cor['n_out_pairs']}); p={cor['mw_p']}",
        "",
        "## How to read",
        "",
        "- H1 pass: `ρ(τ)` carries station/path identity — necessary for aftershock fingerprinting.",
        "- H2 pass: identity is *path azimuth*, not only site response.",
        "- H3 pass: fingerprint does not dissolve over 30+ days — usable across the sequence.",
        "- M7 near-field often has **no valid chain** (clipping); do not use those as ρ textbooks.",
        "- Still not a 3-D structure model; TK dense SM is required for ≥8-station discovery bar.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chain_csv = out / "traces_chain.csv"
    if args.skip_extract and chain_csv.is_file():
        df = pd.read_csv(chain_csv)
        print(f"[ko-chain] reuse {chain_csv} n={len(df)}", flush=True)
    else:
        df = extract_chains(args, out)
    df = annotate_geology(df, Path(args.gem_geojson))
    df.to_csv(out / "traces_chain_annotated.csv", index=False)
    rep = analyze(df, args)
    rep["checkpoint"] = args.checkpoint
    (out / "SUMMARY.json").write_text(json.dumps(rep, indent=2, default=str))
    write_report(out, rep)
    print(json.dumps({k: rep[k] for k in ("verdict", "H1_same_vs_cross_station", "H2_azimuth_within_station", "H3_path_time_stability", "mainshock_valid_chain_rate") if k in rep}, indent=2), flush=True)
    print(f"[ko-chain] wrote {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
