#!/usr/bin/env python3
"""Mars direction E, S0 step 1a: usable frequency band of P and S on quality A-B LF/BB events.
For each event: multitaper-free simple spectra (Hann, 10 s windows) of P (Z) and S (N,E horizontal sum)
vs pre-event noise window (MQS noise_start/noise_end, or 60 s before P), band 0.2-8 Hz.
Response not removed: all ratios used later are same-channel, so response cancels."""
import numpy as np, pandas as pd, obspy, json
from obspy import UTCDateTime as U
P = pd.read_csv("data/mars/mqs_v14_picks.csv")
Q = P[P.type.isin(["LOW_FREQUENCY", "BROADBAND"]) & P.quality.isin(["A", "B"]) & (P.preferred == 1)]
F = np.fft.rfftfreq(200, 0.05)
def spec(tr, t0, L=10.0):
    x = tr.slice(t0, t0 + L).data.astype(float)
    if len(x) < L * 20 - 2: return None
    x = (x - x.mean())[:200] * np.hanning(200)
    return np.abs(np.fft.rfft(x)) ** 2
rows = []
bands = [(0.3, 0.6), (0.6, 1.2), (1.2, 2.4), (2.4, 4.8), (4.8, 8)]
for ev, g in Q.groupby("event"):
    ph = {r.phase: U(r.time) for r in g.itertuples()}
    if "P" not in ph or "S" not in ph: continue
    st = obspy.read(f"data/mars/wave_long/{ev}.mseed").detrend("demean")
    st.filter("highpass", freq=0.1)
    z = st.select(channel="BHZ")[0]; h = st.select(channel="BHN") + st.select(channel="BHE")
    nt = ph.get("noise_start", ph["P"] - 70)
    if nt < z.stats.starttime or nt + 10 > ph["P"]: nt = ph["P"] - 70
    nz = spec(z, nt); nh = sum(spec(t, nt) for t in h)
    pz = spec(z, ph["P"] - 1); sh = sum(spec(t, ph["S"] - 1) for t in h)
    r = dict(event=ev, type=g.type.iloc[0], q=g.quality.iloc[0], SminusP=ph["S"] - ph["P"])
    for lo, hi in bands:
        m = (F >= lo) & (F < hi)
        r[f"P_snr_{lo}"] = float(np.sqrt(pz[m].sum() / nz[m].sum()))
        r[f"S_snr_{lo}"] = float(np.sqrt(sh[m].sum() / nh[m].sum()))
    rows.append(r)
d = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(d.round(1).to_string(index=False))
d.to_csv("results/mars_s0/snr.csv", index=False)
print("\nevents with SNR>=3 per band (P / S):")
for lo, hi in bands:
    print(f" {lo}-{hi} Hz: P {(d[f'P_snr_{lo}']>=3).sum()}  S {(d[f'S_snr_{lo}']>=3).sum()}  of {len(d)}")
