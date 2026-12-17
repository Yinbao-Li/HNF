#!/usr/bin/env python3
"""FORGE S0a (docs/medium_probes/DOMAIN_SCORING_2026-12.md §7.4): are there enough location-matched event pairs that
straddle a stimulation stage whose fracture zone passes through their location?  Catalogue only (GDR 1744).

Pre-specified (written before running):
- quality events: Confidence Index > 65 and Nchannels P >= 100 (README recommendations); also report the
  stricter subset with Nchannels S >= 100.
- pair: |x_a - x_b| <= R_PAIR = 20 m (about 1.5 x median Umax 13 m); a ends before stage k starts, b starts after
  stage k ends (time stages from the catalogue's first/last event).
- "stage k touches the pair site": >= 3 quality stage-k events within R_ZONE = 30 m of the pair midpoint
  (stage k actually fractured/slipped there, so near-source medium may have changed between a and b).
- effective sample per transition = number of disjoint pairs (greedy one-to-one matching, nearest first).
- controls: same matching for pairs with no intervening stage-k activity within R_ZONE (null design).
GO if >= 3 stage transitions each have >= 50 disjoint 'touched' pairs (quality set). Otherwise NO-GO.
Fibre geometry is not used (the 16B trajectory is not in this dataset); this is a necessary, not sufficient, check.
"""
import glob, re, json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
R_PAIR, R_ZONE, MIN_ZONE, GATE_N, GATE_K = 20.0, 30.0, 3, 50, 3
L = []
for f in sorted(glob.glob("data/forge/gdr1744/FOGMORE*.csv")):
    d = pd.read_csv(f); d["stage"] = re.search(r"stg16A_(\w+)\.csv", f).group(1); L.append(d)
d = pd.concat(L, ignore_index=True)
d["t"] = pd.to_datetime(d.FileID.str.strip("_").str[:14], format="%Y%m%d%H%M%S") + pd.to_timedelta(d["relative ot (s)"], unit="s")
X = lambda s: s[["Easting (m)", "Northing (m)", "Depth (m)"]].values
def run(q, label):
    st = q.groupby("stage").t.agg(["min", "max"]).sort_values("min")
    out = {}
    print(f"\n== {label}: {len(q)} events")
    for k, (t0, t1) in st.iterrows():
        A = q[q.t < t0]; B = q[q.t > t1]; Z = q[q.stage == k]
        if len(A) == 0 or len(B) == 0: continue
        tb, tz = cKDTree(X(B)), cKDTree(X(Z))
        cand = []
        for i, xa in enumerate(X(A)):
            for j in tb.query_ball_point(xa, R_PAIR):
                xb = X(B)[j]; mid = 0.5 * (xa + xb)
                nz = len(tz.query_ball_point(mid, R_ZONE))
                cand.append((np.linalg.norm(xa - xb), i, j, nz >= MIN_ZONE))
        cand.sort()
        res = {}
        for touched in (True, False):
            ua, ub, n = set(), set(), 0
            for dist, i, j, tt in cand:
                if tt != touched or i in ua or j in ub: continue
                ua.add(i); ub.add(j); n += 1
            res["touched" if touched else "untouched"] = n
        print(f"  stage {k:>3s}: before {len(A):5d} / after {len(B):5d} events; disjoint pairs <= {R_PAIR:.0f} m: "
              f"touched by stage {res['touched']:4d}, not touched {res['untouched']:4d}")
        out[k] = res
    npass = sum(v["touched"] >= GATE_N for v in out.values())
    print(f"  transitions with >= {GATE_N} touched pairs: {npass} (gate: >= {GATE_K}) -> {'GO' if npass >= GATE_K else 'NO-GO'}")
    return out, npass
q1 = d[(d["Confidence Index"] > 65) & (d["Nchannels P"] >= 100)]
q2 = q1[q1["Nchannels S"] >= 100]
r1 = run(q1, "quality (CI>65, NchP>=100)")
r2 = run(q2, "strict (also NchS>=100)")
json.dump({"quality": r1[0], "quality_npass": r1[1], "strict": r2[0], "strict_npass": r2[1],
           "params": dict(R_PAIR=R_PAIR, R_ZONE=R_ZONE, MIN_ZONE=MIN_ZONE, GATE_N=GATE_N, GATE_K=GATE_K)},
          open("results/forge_s0a.json", "w"), indent=1)
