#!/usr/bin/env python3
"""Mars direction E, S0 steps 2-3: empirical single-event error of a differential-t* measurement
and power to separate wet (Q~100) from dry (Q~1000) mid-crust.

Measurement (generic for any later-arrival vs direct comparison on the same channel, so response cancels):
  ln[A_late(f)/A_direct(f)] = c - pi * dt* * f  + error
  direct window W0 = [ph-0.5, ph+4.5] s, late window W1 = [ph+5.5, ph+10.5] s (where intra-mid-crust
  reverberations PpPs/PpSs/PsPs of the ~10/~20 km interfaces are expected for P; same offsets after S).
  Multitaper (dpss NW=2, 3 tapers), frequencies where both windows have SNR >= 2 vs a same-length
  pre-event noise window; slope fitted by WLS within [fmin, fmax] per band set; >= 4 usable frequencies.
Signal to detect: two extra S legs in an 8.5 km layer, Vs = 3 km/s: dt*(wet) - dt*(dry) = 0.057-0.006 = 0.051 s,
  i.e. a slope difference of pi*0.051 = 0.160 per Hz. (A Ps(I2)-vs-Ps(I1) comparison gives ~0.02 s: 0.06 per Hz.)
Event-to-event SD of the slope (includes noise + real path/source/interface variability) sets the error.
N needed (two-sided alpha .05, 80% power, deciding between two point hypotheses with a one-sample mean):
  N = ((1.96+0.84) * SD / delta)^2."""
import numpy as np, pandas as pd, obspy, json
from obspy import UTCDateTime as U
from scipy.signal.windows import dpss
DT = 0.05
P = pd.read_csv("data/mars/mqs_v14_picks.csv")
Q = P[P.type.isin(["LOW_FREQUENCY", "BROADBAND"]) & P.quality.isin(["A", "B"]) & (P.preferred == 1)]
L = 5.0; n = int(L / DT); TAP = dpss(n, 2, 3); NF = 512; F = np.fft.rfftfreq(NF, DT)
def mt(x):
    x = x - x.mean()
    return np.mean([np.abs(np.fft.rfft(x * t, NF)) ** 2 for t in TAP], 0)
def win(trs, t0):
    out = 0
    for tr in trs:
        x = tr.slice(t0, t0 + L).data.astype(float)[:n]
        if len(x) < n: return None
        out = out + mt(x)
    return out
res = []
for ev, g in Q.groupby("event"):
    ph = {r.phase: U(r.time) for r in g.itertuples()}
    if "P" not in ph or "S" not in ph: continue
    st = obspy.read(f"data/mars/wave_long/{ev}.mseed").detrend("demean"); st.filter("highpass", freq=0.15)
    comps = {"P": st.select(channel="BHZ"), "S": st.select(channel="BHN") + st.select(channel="BHE")}
    for phase in ("P", "S"):
        trs = comps[phase]; t = ph[phase]
        N0 = win(trs, ph["P"] - 80); N1 = win(trs, ph["P"] - 70)
        A0 = win(trs, t - 0.5); A1 = win(trs, t + 5.5)
        if any(v is None for v in (N0, N1, A0, A1)): continue
        nz = 0.5 * (N0 + N1)
        for lo, hi in ((0.3, 1.2), (0.5, 2.5), (1.0, 4.0)):
            m = (F >= lo) & (F <= hi) & (A0 >= 4 * nz) & (A1 >= 4 * nz)  # amplitude SNR >= 2
            if m.sum() < 4: continue
            y = 0.5 * np.log((A1[m] - nz[m]) / (A0[m] - nz[m])); f = F[m]
            b, c = np.polyfit(f, y, 1)
            # noise-only slope error via the two noise windows treated as signal (same mask)
            res.append(dict(event=ev, phase=phase, band=f"{lo}-{hi}", nfreq=int(m.sum()), slope=float(b),
                            dtstar=float(-b / np.pi), fspan=float(f.max() - f.min())))
d = pd.DataFrame(res)
d.to_csv("results/mars_s0/ratio_slopes.csv", index=False)
out = {"delta_slope_2S_legs": 0.160, "delta_slope_PsI2_vs_PsI1": 0.063, "rows": {}}
print("Per-event slope of ln(A_late/A_direct) vs f [1/Hz]; dt* = -slope/pi\n")
for (phase, band), g in d.groupby(["phase", "band"]):
    sd = g.slope.std(ddof=1) if len(g) > 2 else np.nan
    # robust SD (MAD) too, against outliers
    rsd = 1.4826 * np.median(np.abs(g.slope - g.slope.median())) if len(g) > 2 else np.nan
    nneed = {k: float(((2.8 * rsd) / dl) ** 2) for k, dl in (("2S_legs", 0.160), ("PsI2-PsI1", 0.063))}
    power = {}
    for k, dl in (("2S_legs", 0.160), ("PsI2-PsI1", 0.063)):
        se = rsd / np.sqrt(len(g)); from scipy.stats import norm
        power[k] = float(norm.cdf(dl / se - 1.96)) if se > 0 else np.nan
    print(f"{phase} {band:8s} n_events={len(g):2d}  median slope={g.slope.median():+.2f}  SD={sd:.2f}  robustSD={rsd:.2f}  "
          f"N needed (2S legs)={nneed['2S_legs']:.0f}  (Ps diff)={nneed['PsI2-PsI1']:.0f}  "
          f"power with n: 2S={power['2S_legs']:.2f}, Ps={power['PsI2-PsI1']:.2f}")
    print("    events:", ", ".join(f"{r.event}:{r.slope:+.2f}" for r in g.itertuples()))
    out["rows"][f"{phase}_{band}"] = dict(n=len(g), median=float(g.slope.median()), sd=float(sd), robust_sd=float(rsd),
                                          n_needed=nneed, power=power)
json.dump(out, open("results/mars_s0/ratio_power.json", "w"), indent=1)
