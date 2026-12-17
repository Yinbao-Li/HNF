#!/usr/bin/env python3
"""FORGE S0b-0 pilot: noise floor of pair-difference observables along the 16B fibre.
Model-free proxy for the HNF deviation field alpha (a medium change between two co-located events shows up as
along-fibre structure in these per-channel differences). Per pair (a before, b after), per channel (16B, 1 m):
  dlnA  : ln RMS_b / RMS_a in [ot, ot+1.45] s, 20-250 Hz, minus pair median (source size)
  tau   : CC lag (ms, parabolic sub-sample) in the same window, minus pair median (origin-time error)
  dec   : 1 - max normalized CC in the coda window [ot+0.8, ot+1.45] s (waveform decorrelation)
Profiles are averaged in 50-channel (~51 m) blocks; channels with SNR > 10 in both events only.
Per-pair summary statistics:
  S_A  = SD over blocks of block-mean dlnA after removing a cubic trend in channel (localised amplitude change)
  S_T  = same for tau
  D    = median dec over channels
Null pairs (same stage, >=2 h apart, no stage in between) give the noise floor; touched pairs straddle stage 6.
Reported: per-kind medians, Mann-Whitney p, and N pairs per arm for 80% power at the observed difference
(provisional: n=7 per arm)."""
import numpy as np, pandas as pd, obspy, json
from scipy.signal import butter, sosfiltfilt
from scipy.stats import mannwhitneyu
FS = 1000.0; SOS = butter(4, [20, 250], "bandpass", fs=FS, output="sos")
p = pd.read_csv("results/forge_s0b_pilot_pairs.csv", keep_default_na=False)
def load(r):
    st = obspy.read("data/forge/gdr1824_pilot/" + r.key.split("/")[-1], format="SEGY")
    X = sosfiltfilt(SOS, np.array([tr.data for tr in st], dtype=np.float64), axis=1)
    i0 = int(round(r.rel_ot * FS))
    nz = np.sqrt((X[:, 50:i0 - 60] ** 2).mean(1)) + 1e-12
    return X, i0, nz
def xcorr(a, b, maxlag=20):
    a = a - a.mean(); b = b - b.mean()
    n = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-30
    lags = np.arange(-maxlag, maxlag + 1)
    c = np.array([(a[max(0, -l):len(a) - max(0, l)] * b[max(0, l):len(b) - max(0, -l)]).sum() for l in lags]) / n
    k = int(np.argmax(c))
    if 0 < k < len(c) - 1:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]; d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else: d = 0.0
    return lags[k] + d, c[k]
out = []
for (kind, pair), g in p.groupby(["kind", "pair"]):
    ra, rb = g[g.role == "a"].iloc[0], g[g.role == "b"].iloc[0]
    (Xa, ia, na), (Xb, ib, nb) = load(ra), load(rb)
    W = min(int(1.45 * FS), Xa.shape[1] - ia, Xb.shape[1] - ib); C0 = int(0.8 * FS)
    nch = min(len(Xa), len(Xb))
    A = Xa[:nch, ia:ia + W]; B = Xb[:nch, ib:ib + W]
    snr = np.minimum(np.abs(A).max(1) / na[:nch], np.abs(B).max(1) / nb[:nch])
    ok = snr > 10
    dlnA = np.log(np.sqrt((B ** 2).mean(1)) / np.sqrt((A ** 2).mean(1)))
    tau = np.full(nch, np.nan); dec = np.full(nch, np.nan)
    for c in np.nonzero(ok)[0]:
        tau[c] = xcorr(A[c], B[c])[0]
        dec[c] = 1 - xcorr(A[c, C0:], B[c, C0:], 5)[1]
    dlnA = np.where(ok, dlnA - np.nanmedian(dlnA[ok]), np.nan); tau = tau - np.nanmedian(tau)
    blk = np.arange(nch) // 50
    def S(v):
        m = pd.Series(v).groupby(blk).agg(lambda s: s.mean() if s.notna().sum() >= 25 else np.nan)
        x = m.index.values[m.notna()]; y = m.values[m.notna()]
        r = y - np.polyval(np.polyfit(x, y, 3), x)
        return float(np.std(r)), m
    SA, mA = S(dlnA); ST, mT = S(tau)
    sep = float(np.linalg.norm(ra[["E", "N", "Z"]].values.astype(float) - rb[["E", "N", "Z"]].values.astype(float)))
    dt_h = (pd.Timestamp(rb.t) - pd.Timestamp(ra.t)).total_seconds() / 3600
    out.append(dict(kind=kind, pair=pair, sep_m=sep, dt_h=abs(dt_h), nchan=int(ok.sum()), S_A=SA, S_T_ms=ST,
                    D=float(np.nanmedian(dec)), medSNR=float(np.median(snr[ok]))))
    np.save(f"results/forge_s0b_profile_{kind}_{pair}.npy", np.vstack([dlnA, tau, dec]))
d = pd.DataFrame(out); pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
res = {}
for m in ("S_A", "S_T_ms", "D"):
    a, b = d[d.kind == "null"][m], d[d.kind == "touched"][m]
    p_ = mannwhitneyu(b, a, alternative="greater").pvalue
    sd = np.sqrt(0.5 * (a.var() + b.var())); delta = b.median() - a.median()
    n80 = float(2 * ((1.96 + 0.84) * sd / delta) ** 2) if delta > 0 else float("inf")
    res[m] = dict(null_median=float(a.median()), touched_median=float(b.median()), p_greater=float(p_), sd=float(sd), n_per_arm_80=n80)
    print(f"{m:7s} null median {a.median():.4f}  touched median {b.median():.4f}  MWU p(touched>null)={p_:.3f}  "
          f"N/arm for 80% at observed diff: {n80:.0f}")
print("separation (m) null/touched:", d.groupby("kind").sep_m.median().round(1).to_dict(),
      " time gap (h):", d.groupby("kind").dt_h.median().round(1).to_dict())
json.dump(dict(pairs=out, summary=res), open("results/forge_s0b_pilot.json", "w"), indent=1, default=lambda o: o.item())
