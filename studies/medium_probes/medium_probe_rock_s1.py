#!/usr/bin/env python3
"""N3: rerun the S1 held-out comparison on rock stations only (Berg 2021 Vs(0 km) >= 2.0 km/s).
Rule pre-stated in docs/medium_probes/MEDIUM_PROBE_STUDY_DESIGN.md §8d (N3)."""
import json, sys, zlib
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from studies.medium_probes.medium_probe_s1_models import build, fit, nll
from studies.medium_probes.medium_probe_near_station import berg_site

Z = np.load("results/medium_probe/s1_envelopes.npz")
meta = pd.read_csv("results/medium_probe/s1_envelopes_meta.csv")
B = pd.read_csv("data/external_tomo/SoCal-BergEtAl2021-UpperCrustVsandVpVs.r0.0.csv", sep="|", comment="#")
st = meta.groupby(["receiver_latitude", "receiver_longitude"]).size().reset_index()
st[["vs0", "z10"]] = berg_site(st.receiver_latitude.values, st.receiver_longitude.values, B)
meta = meta.merge(st[["receiver_latitude", "receiver_longitude", "vs0"]], how="left")
rock = (meta.vs0 >= 2.0).values
fold = np.array([zlib.crc32(str(s).encode()) % 2 for s in meta.source_id])
rng = np.random.default_rng(0)
models = ["Qc", "RT3D_gb", "RT3D_gb_c", "EMP0"]
out = []
for bi, band in enumerate(["2-4", "4-8", "8-16"]):
    ok, r, Y = build(Z["env"], Z["noise"], meta, bi, float(Z["dt"]), float(Z["t0"]), 4.0)
    sel = np.nonzero(ok & rock & (meta.source_distance_km.values < 80))[0]
    if len(sel) > 6000:
        sel = np.sort(rng.choice(sel, 6000, replace=False))
    rr, YY, ff, ev = r[sel], Y[sel], fold[sel], meta.source_id.values[sel]
    print(f"\n== band {band} Hz, rock stations, 20-80 km: N={len(sel)}, stations={meta.loc[sel, 'receiver_code'].nunique()}", flush=True)
    ho = {}
    for m in models:
        h = np.zeros(len(sel))
        for f in (0, 1):
            th, C = fit(m, rr[ff == f], YY[ff == f])
            h[ff != f] = nll(m, th, C, rr[ff != f], YY[ff != f])
        ho[m] = h
        th, _ = fit(m, rr, YY)
        print(f"  {m:10s} theta={np.round(th, 4)}  held-out NLL/trace={h.mean():.4f}", flush=True)
    ue, inv = np.unique(ev, return_inverse=True)
    row = dict(band=band, N=len(sel))
    for m in ("Qc", "EMP0", "RT3D_gb_c"):
        d = ho[m] - ho["RT3D_gb"]; s_ev = np.bincount(inv, d); n_ev = np.bincount(inv)
        bs = [(w * s_ev).sum() / (w * n_ev).sum() for w in (np.bincount(rng.integers(0, len(ue), len(ue)), minlength=len(ue)) for _ in range(500))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row[f"{m} - RT3D_gb"] = [float(d.mean()), float(lo), float(hi)]
        print(f"  held-out dNLL ({m} - RT3D_gb) = {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  (>0: RT3D_gb better)", flush=True)
    row["pass"] = bool(row["Qc - RT3D_gb"][1] > 0 and row["EMP0 - RT3D_gb"][1] > 0)
    print("  N3 pass:", row["pass"])
    out.append(row)
json.dump(out, open("results/medium_probe/rock_s1.json", "w"), indent=1)
