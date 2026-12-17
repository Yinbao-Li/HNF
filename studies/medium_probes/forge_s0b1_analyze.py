#!/usr/bin/env python3
"""FORGE S0b-1 analysis (spec in studies/medium_probes/forge_s0b1_select_download.py). Channels 1200-3519 of 16B."""
import numpy as np, pandas as pd, json, os
from scipy.signal import butter, sosfiltfilt
FS = 1000.0; C0 = 1200; NCH = 3520 - C0; TRB = 240 + 3000 * 4
BANDS = {"hi": butter(4, [20, 250], "bandpass", fs=FS, output="sos"), "lo": butter(4, [20, 80], "bandpass", fs=FS, output="sos")}
P = pd.read_csv("results/forge_s0b1_pairs.csv")
def raw(key):
    b = open(os.path.join("data/forge/gdr1824_s0b1", key.split("/")[-1].replace(".sgy", f"_ch{C0}-3519.f4be")), "rb").read()
    return np.frombuffer(b, dtype=np.uint8).reshape(NCH, TRB)[:, 240:].copy().view(">f4").astype(np.float64)
def cc_max(a, b, maxlag):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    n = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-30
    best = np.full(len(a), -1.0); L = a.shape[1]
    for l in range(-maxlag, maxlag + 1):
        c = (a[:, max(0, -l):L - max(0, l)] * b[:, max(0, l):L - max(0, -l)]).sum(1) / n
        best = np.maximum(best, c)
    return best
rows = []
for (s, arm, pair), g in P.groupby(["stratum", "arm", "pair"]):
    ra, rb = g[g.role == "a"].iloc[0], g[g.role == "b"].iloc[0]
    Ra, Rb = raw(ra.key), raw(rb.key)
    rec = dict(stratum=s, arm=arm, pair=pair, dt=ra["dt"], dose=ra["dose"], sep=ra["sep"])
    for bn, sos in BANDS.items():
        A = sosfiltfilt(sos, Ra, axis=1); B = sosfiltfilt(sos, Rb, axis=1)
        ia, ib = int(round(ra.rel_ot * FS)), int(round(rb.rel_ot * FS))
        W = min(1450, 3000 - ia, 3000 - ib)
        na = np.sqrt((A[:, 50:ia - 60] ** 2).mean(1)) + 1e-12; nb = np.sqrt((B[:, 50:ib - 60] ** 2).mean(1)) + 1e-12
        A = A[:, ia:ia + W]; B = B[:, ib:ib + W]
        ok = np.minimum(np.abs(A).max(1) / na, np.abs(B).max(1) / nb) > 10
        dec = 1 - cc_max(A[ok, 800:], B[ok, 800:], 5)
        dl = np.log(np.sqrt((B[ok] ** 2).mean(1)) / np.sqrt((A[ok] ** 2).mean(1))); dl -= np.median(dl)
        ch = np.nonzero(ok)[0]; blk = ch // 50
        m = pd.Series(dl).groupby(blk).mean(); cnt = pd.Series(dl).groupby(blk).size(); m = m[cnt >= 25]
        x = m.index.values.astype(float); y = m.values
        SA = float(np.std(y - np.polyval(np.polyfit(x, y, 3), x))) if len(x) > 6 else np.nan
        rec.update({f"D_{bn}": float(np.median(dec)), f"S_A_{bn}": SA, f"nch_{bn}": int(ok.sum())})
    rows.append(rec)
d = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(d.round(3).to_string(index=False))
rng = np.random.default_rng(0)
def strat_perm(metric, nperm=20000):
    obs = sum(g[g.arm == "HIGH"][metric].mean() - g[g.arm == "LOW"][metric].mean() for _, g in d.groupby("stratum"))
    cnt = 0
    for _ in range(nperm):
        tot = 0
        for _, g in d.groupby("stratum"):
            lab = rng.permutation(g.arm.values); v = g[metric].values
            tot += v[lab == "HIGH"].mean() - v[lab == "LOW"].mean()
        cnt += tot >= obs - 1e-12
    return obs, (cnt + 1) / (nperm + 1)
res = {}
print()
for m in ("D_hi", "S_A_hi", "D_lo", "S_A_lo"):
    obs, p = strat_perm(m); res[m] = dict(sum_of_stratum_diffs=float(obs), p_one_sided=float(p))
    tag = "PRIMARY" if m == "D_hi" else "secondary"
    print(f"{m:7s} ({tag}) HIGH-LOW summed over strata = {obs:+.4f}, stratified permutation p = {p:.4f}")
    print("    by stratum:", {s: {a: round(float(g[g.arm == a][m].median()), 3) for a in ("LOW", "HIGH")} for s, g in d.groupby("stratum")})
verdict = "GO" if res["D_hi"]["p_one_sided"] < 0.05 else "NO-GO"
print("\nVerdict (pre-specified, primary D_hi, p<0.05):", verdict)
# drift check: LOW-dose arm, S2 (24-48 h) vs S1 (1-6 h)
lo = d[d.arm == "LOW"]
print("drift check, LOW dose: D_hi median S1 (1-6 h) =", round(lo[lo.stratum == "S1"].D_hi.median(), 3), " S2 (24-48 h) =", round(lo[lo.stratum == "S2"].D_hi.median(), 3))
json.dump(dict(pairs=rows, tests=res, verdict=verdict), open("results/forge_s0b1.json", "w"), indent=1, default=lambda o: o.item())
