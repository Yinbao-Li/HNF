#!/usr/bin/env python3
"""Near-station coda tests (exploratory; hypotheses pre-stated in docs/medium_probes/MEDIUM_PROBE_STUDY_DESIGN.md §8d).

Observable: Y_w = log(E_w / E_last) after S (windows as in S1), per trace and band.
Per station: Y_w = a_w + s_w * ln(r / 50 km), w = 1, 2.

N1: co-located PB borehole (EH) vs surface pairs, common events only: s1(surface) - s1(borehole).
N2: station s1, a1 vs Berg et al. (2021) near-surface Vs (0 km) and Z1.0 (Spearman, station = unit).
Uses the blinded S1 envelope set (#2/#5 cells excluded).

  PYTHONPATH=. python studies/medium_probes/medium_probe_near_station.py
"""
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from studies.medium_probes.medium_probe_s1_models import build  # noqa: E402

PAIRS = [("B087", "AZ.FRD"), ("B084", "AZ.PFO"), ("B081", "AZ.KNW"), ("B093", "AZ.CRY"), ("B082", "CI.DNR"), ("B086", "AZ.SND")]
BANDS = ["2-4", "4-8", "8-16"]
rng = np.random.default_rng(0)


def slope_fit(r, Y):
    X = np.column_stack([np.ones(len(r)), np.log(r / 50.0)])
    return np.linalg.lstsq(X, Y, rcond=None)[0]  # rows: a, s ; cols: w0, w1, w2


def berg_site(lat, lon, B):
    out = []
    for la, lo in zip(lat, lon):
        g = B[(np.abs(B.latitude - la) < 0.026) & (np.abs(B.longitude - lo) < 0.026)]
        if g.empty or not np.isfinite(g.vs).any():
            out.append((np.nan, np.nan)); continue
        g = g.groupby("depth").vs.mean().dropna().sort_index()
        vs0 = g.iloc[0] if g.index[0] == 0.0 else np.nan
        z10 = g.index[np.argmax(g.values >= 1.0)] if (g.values >= 1.0).any() else np.nan
        out.append((vs0, z10))
    return np.array(out)


def main():
    Z = np.load("results/medium_probe/s1_envelopes.npz")
    meta = pd.read_csv("results/medium_probe/s1_envelopes_meta.csv")
    meta["sta"] = np.where(meta.network_code == "PB", meta.receiver_code + "." + meta.receiver_type,
                           meta.network_code + "." + meta.receiver_code)
    B = pd.read_csv("data/external_tomo/SoCal-BergEtAl2021-UpperCrustVsandVpVs.r0.0.csv", sep="|", comment="#")
    res = {"N1": [], "N2": []}
    for bi, band in enumerate(BANDS):
        ok, r, Y = build(Z["env"], Z["noise"], meta, bi, float(Z["dt"]), float(Z["t0"]), 4.0)
        # ---- N1
        print(f"\n=== band {band} Hz: N1 co-located pairs (common events; s1 = d(log E1/E_last)/d ln r)")
        for bh, sf in PAIRS:
            mb = ok & (meta.sta.values == f"{bh}.EH"); ms = ok & (meta.sta.values == sf)
            ev = np.intersect1d(meta.source_id.values[mb], meta.source_id.values[ms])
            ib = np.nonzero(mb)[0][np.isin(meta.source_id.values[mb], ev)]
            is_ = np.nonzero(ms)[0][np.isin(meta.source_id.values[ms], ev)]
            ib = ib[np.unique(meta.source_id.values[ib], return_index=True)[1]]
            is_ = is_[np.unique(meta.source_id.values[is_], return_index=True)[1]]
            if len(ev) < 20:
                print(f"  {bh}-{sf}: only {len(ev)} common events, skipped"); continue
            d_s1, d_lvl = [], []
            for _ in range(500):
                k = rng.integers(0, len(ev), len(ev))
                cb, cs = slope_fit(r[ib][k], Y[ib][k]), slope_fit(r[is_][k], Y[is_][k])
                d_s1.append(cs[1, 1] - cb[1, 1]); d_lvl.append(cs[0, 1] - cb[0, 1])
            cb, cs = slope_fit(r[ib], Y[ib]), slope_fit(r[is_], Y[is_])
            row = dict(band=band, pair=f"{bh}-{sf}", n_ev=int(len(ev)), s1_bh=float(cb[1, 1]), s1_sf=float(cs[1, 1]),
                       d_s1=float(cs[1, 1] - cb[1, 1]), d_s1_ci=[float(x) for x in np.percentile(d_s1, [2.5, 97.5])],
                       a1_bh=float(cb[0, 1]), a1_sf=float(cs[0, 1]), d_a1_ci=[float(x) for x in np.percentile(d_lvl, [2.5, 97.5])],
                       a2_bh=float(cb[0, 2]), a2_sf=float(cs[0, 2]))
            res["N1"].append(row)
            print(f"  {row['pair']:12s} n_ev={len(ev):4d}  s1 borehole {row['s1_bh']:+.2f}  surface {row['s1_sf']:+.2f}  "
                  f"diff {row['d_s1']:+.2f} CI[{row['d_s1_ci'][0]:+.2f},{row['d_s1_ci'][1]:+.2f}] | "
                  f"a1 bh {row['a1_bh']:.2f} sf {row['a1_sf']:.2f}  a2 bh {row['a2_bh']:.2f} sf {row['a2_sf']:.2f}")
        # ---- N2
        for dname, dmax in (("20-120 km", 120), ("20-80 km", 80)):
            rows = []
            for sta, g in meta[ok & (meta.source_distance_km.values < dmax)].groupby("sta"):
                if len(g) < 80 or g.source_distance_km.max() - g.source_distance_km.min() < 30:
                    continue
                idx = g.index.values
                c = slope_fit(r[idx], Y[idx])
                rows.append(dict(sta=sta, n=len(g), lat=g.receiver_latitude.iloc[0], lon=g.receiver_longitude.iloc[0],
                                 a1=c[0, 1], s1=c[1, 1], a2=c[0, 2], s2=c[1, 2]))
            S = pd.DataFrame(rows)
            S[["vs0", "z10"]] = berg_site(S.lat.values, S.lon.values, B)
            S["is_bh"] = S.sta.str.endswith(".EH") & S.sta.str.startswith("B")
            S.to_csv(f"results/medium_probe/near_station_{band}_{dmax}km.csv", index=False)
            print(f"\n=== band {band} Hz, {dname}: N2 station-level ({len(S)} stations, {int(S.vs0.notna().sum())} inside Berg model)")
            for y in ("s1", "a1", "s2", "a2"):
                for x in ("vs0", "z10"):
                    m = S[x].notna()
                    rho, p = spearmanr(S.loc[m, x], S.loc[m, y])
                    prim = " <- PRIMARY" if (band == "2-4" and y == "s1" and x == "vs0" and dmax == 120) else ""
                    res["N2"].append(dict(band=band, dist=dname, y=y, x=x, n=int(m.sum()), rho=float(rho), p=float(p)))
                    print(f"  {y} vs {x}: rho={rho:+.2f}  p={p:.3g}  n={m.sum()}{prim}")
            print(f"  station s1 median {S.s1.median():+.2f} (IQR {S.s1.quantile(.25):+.2f}..{S.s1.quantile(.75):+.2f}); "
                  f"by network: " + ", ".join(f"{k}:{v:+.2f}" for k, v in S.groupby(S.sta.str.split('.').str[0].where(~S.is_bh, 'PB-EH')).s1.median().items()))
    json.dump(res, open("results/medium_probe/near_station.json", "w"), indent=1)
    print("saved results/medium_probe/near_station.json")


if __name__ == "__main__":
    main()
