#!/usr/bin/env python3
"""FORGE S0b-1 (pre-specified before download, 2026-12-03).
Question: at matched time gap, does more intervening fracturing activity near a co-located event pair increase
the pair's along-fibre waveform difference?  (Pilot S0b-0 was confounded: touched pairs 30 h apart, null 6 h.)
Pairs: quality events (CI>65, NchP>=100), separation <= 10 m, both events min(SNR P,S) >= 10.
dose = number of catalogue events (any quality) within 30 m of the pair midpoint occurring between the two events.
Strata (time gap): S1 = 1-6 h, S2 = 24-48 h.  Arms: LOW dose (<= 5 in S1, <= 20 in S2) vs HIGH dose (> 100).
5 disjoint pairs per arm per stratum (highest min SNR first; no event reused) -> 20 pairs, 40 events.
AMENDMENT (before any waveform analysis, after download of S1 only): no 24-48 h pairs exist at catalogue
SNR>=10, so S2 := 6-24 h, LOW dose <= 20, HIGH > 100, catalogue min SNR >= 5 for S2 only. S1 unchanged.
Data: 16B channels 1200-3519 only (byte-range read of the trace-ordered SEG-Y; channels < 1200 have SNR < ~100x lower).
Primary metric D = median coda decorrelation (1 - max CC, window ot+0.8..ot+1.45 s, 20-250 Hz) over channels with SNR>10.
Test: HIGH > LOW, stratified permutation (dose labels shuffled within stratum), one-sided p < 0.05 -> GO to main test.
Secondary (reported, not gating): S_A, D in 20-80 Hz.
"""
import glob, re, json, os, sys, urllib.request
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
L = []
for f in sorted(glob.glob("data/forge/gdr1744/FOGMORE*.csv")):
    d = pd.read_csv(f); d["stage"] = re.search(r"stg16A_(\w+)\.csv", f).group(1); L.append(d)
d = pd.concat(L, ignore_index=True)
d["t"] = pd.to_datetime(d.FileID.str.strip("_").str[:14], format="%Y%m%d%H%M%S") + pd.to_timedelta(d["relative ot (s)"], unit="s")
allX = d[["Easting (m)", "Northing (m)", "Depth (m)"]].values; allT = d.t.values.astype("datetime64[ms]").astype(np.int64)
q = d[(d["Confidence Index"] > 65) & (d["Nchannels P"] >= 100) & (np.minimum(d["SNR mean P"], d["SNR mean S"]) >= 5)].reset_index(drop=True)
X = q[["Easting (m)", "Northing (m)", "Depth (m)"]].values; T = q.t.values.astype("datetime64[ms]").astype(np.int64)
snr = np.minimum(q["SNR mean P"].values, q["SNR mean S"].values)
ta = cKDTree(allX); rows = []
for i, j in cKDTree(X).query_pairs(10.0):
    if T[i] > T[j]: i, j = j, i
    dt = (T[j] - T[i]) / 3.6e6
    nb = np.array(ta.query_ball_point(0.5 * (X[i] + X[j]), 30.0), dtype=int)
    dose = int(((allT[nb] > T[i]) & (allT[nb] < T[j])).sum())
    rows.append((i, j, dt, dose, min(snr[i], snr[j]), float(np.linalg.norm(X[i] - X[j]))))
r = pd.DataFrame(rows, columns=["i", "j", "dt", "dose", "snr", "sep"])
spec = [("S1", 1, 6, 5, 10), ("S2", 6, 24, 20, 5)]
used, sel = set(), []
for s, lo, hi, lowmax, smin in spec:
    for arm, m in (("LOW", lambda x: x <= lowmax), ("HIGH", lambda x: x > 100)):
        c = r[(r.dt >= lo) & (r.dt <= hi) & m(r.dose) & (r.snr >= smin)].sort_values("snr", ascending=False)
        n = 0
        for x in c.itertuples():
            if x.i in used or x.j in used: continue
            used.update([x.i, x.j]); sel.append(dict(stratum=s, arm=arm, pair=n, dt=x.dt, dose=x.dose, snr=x.snr, sep=x.sep, a=x.i, b=x.j)); n += 1
            if n == 5: break
S = pd.DataFrame(sel)
print(S.groupby(["stratum", "arm"]).agg(n=("pair", "size"), dt=("dt", "median"), dose=("dose", "median"), snr=("snr", "median"), sep=("sep", "median")))
keys = json.load(open(sys.argv[1]))
k16 = {re.search(r"_(\d{14}\.\d{3})\.sgy", k).group(1): k for k, s in keys if "/16B/" in k}
out = []
for x in S.itertuples():
    for role, e in (("a", x.a), ("b", x.b)):
        fid = q.FileID[e].strip("_")
        out.append(dict(stratum=x.stratum, arm=x.arm, pair=x.pair, role=role, fileid=fid, key=k16[fid], dt=x.dt, dose=x.dose,
                        sep=x.sep, rel_ot=q["relative ot (s)"][e], snrP=q["SNR mean P"][e], snrS=q["SNR mean S"][e], MwP=q["Mw P"][e]))
O = pd.DataFrame(out); O.to_csv("results/forge_s0b1_pairs.csv", index=False)
# byte-range download of channels C0..3519
C0, NTR, TRB, HDR = 1200, 3520, 240 + 3000 * 4, 3600
D = "data/forge/gdr1824_s0b1"; os.makedirs(D, exist_ok=True)
tot = 0
for k in O.key.unique():
    fn = os.path.join(D, k.split("/")[-1].replace(".sgy", f"_ch{C0}-{NTR-1}.f4be"))
    if os.path.exists(fn): continue
    req = urllib.request.Request("https://gdr-data-lake.s3.amazonaws.com/" + k, headers={"Range": f"bytes={HDR + C0 * TRB}-{HDR + NTR * TRB - 1}"})
    b = urllib.request.urlopen(req, timeout=300).read(); assert len(b) == (NTR - C0) * TRB, len(b)
    open(fn, "wb").write(b); tot += len(b)
print(f"downloaded {len(O.key.unique())} files, {tot/1e9:.2f} GB")
