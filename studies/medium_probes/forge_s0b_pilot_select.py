#!/usr/bin/env python3
"""FORGE S0b-0 pilot: pick ~10 'touched' pairs (straddling stage 6, as in S0a) and ~10 null pairs
(same stage 6, >= 2 h apart, no stage in between), highest min(SNR mean S) first; write pair list and URLs."""
import glob, re, json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
L = []
for f in sorted(glob.glob("data/forge/gdr1744/FOGMORE*.csv")):
    d = pd.read_csv(f); d["stage"] = re.search(r"stg16A_(\w+)\.csv", f).group(1); L.append(d)
d = pd.concat(L, ignore_index=True)
d["t"] = pd.to_datetime(d.FileID.str.strip("_").str[:14], format="%Y%m%d%H%M%S") + pd.to_timedelta(d["relative ot (s)"], unit="s")
q = d[(d["Confidence Index"] > 65) & (d["Nchannels P"] >= 100)].reset_index(drop=True)
X = q[["Easting (m)", "Northing (m)", "Depth (m)"]].values
snr = np.minimum(q["SNR mean P"].values, q["SNR mean S"].values)
st = q.groupby("stage").t.agg(["min", "max"])
K = "6"; t0, t1 = st.loc[K]
A = np.where(q.t < t0)[0]; B = np.where(q.t > t1)[0]; Z = np.where(q.stage == K)[0]
tb, tz = cKDTree(X[B]), cKDTree(X[Z])
touched = []
for i in A:
    for jj in tb.query_ball_point(X[i], 20.0):
        j = B[jj]; mid = 0.5 * (X[i] + X[j])
        if len(tz.query_ball_point(mid, 30.0)) >= 3: touched.append((min(snr[i], snr[j]), i, j))
null = []
for a, b in tz.query_pairs(20.0):
    i, j = Z[a], Z[b]
    if abs((q.t[i] - q.t[j]).total_seconds()) >= 7200: null.append((min(snr[i], snr[j]), i, j))
def pick(c, n=7):
    c.sort(reverse=True); used, out = set(), []
    for s, i, j in c:
        if i in used or j in used: continue
        used.update([i, j]); out.append((i, j))
        if len(out) == n: break
    return out
keys = json.load(open("/tmp/claude-1000/-home-bob--claude-spares-spare-EOUiHY/cd85413a-aca5-4d4f-b9ac-564db04027ed/scratchpad/gdr1824_keys.json"))
k16 = {re.search(r"_(\d{14}\.\d{3})\.sgy", k).group(1): k for k, s in keys if "/16B/" in k}
rows = []
for kind, ps in (("touched", pick(touched)), ("null", pick(null))):
    for n, (i, j) in enumerate(ps):
        for role, e in (("a", i), ("b", j)):
            fid = q.FileID[e].strip("_")
            rows.append(dict(kind=kind, pair=n, role=role, fileid=fid, key=k16[fid], stage=q.stage[e], t=str(q.t[e]),
                             E=X[e, 0], N=X[e, 1], Z=X[e, 2], rel_ot=q["relative ot (s)"][e], snrP=q["SNR mean P"][e],
                             snrS=q["SNR mean S"][e], MwP=q["Mw P"][e]))
p = pd.DataFrame(rows); p.to_csv("results/forge_s0b_pilot_pairs.csv", index=False)
print(p.groupby("kind").agg(n=("key", "size"), snrS=("snrS", "median"), snrP=("snrP", "median")))
open("data/forge/gdr1824_pilot_urls.txt", "w").write("\n".join("https://gdr-data-lake.s3.amazonaws.com/" + k for k in p.key.unique()) + "\n")
print(len(p.key.unique()), "files")
