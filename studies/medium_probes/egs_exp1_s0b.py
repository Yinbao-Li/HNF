#!/usr/bin/env python3
"""EGS Collab Exp 1, S0b (docs/medium_probes/GROUND_TRUTH_CANDIDATES_2026-12.md §7): conventional CASSM measures vs injection.

Data: data/egs_collab/exp1_s0b/dat/<epoch>_<cytek>_<file>.dat (sources Cytek 0,1,2,14; 2018-05-20 baseline, 2018-05-24 test),
      hyd/may24_25_hydraulic_1s.csv (UTC), ../meta_exp1/{Geode_01.txt, SigmaV...xlsx, events_164.csv}.
Measures per source-receiver pair and epoch, relative to the 2018-05-20 median reference:
  dt  first-arrival delay (cross-correlation, P window)           [velocity]
  dlnA ln RMS-amplitude ratio in the P window                     [attenuation / transmission]
  dfc  centroid-frequency shift in the P window (Hz)              [attenuation]
  dec  coda decorrelation 1 - max CC in onset+2..12 ms            [scattering]
Time zone of CASSM folders is unknown: hypotheses UTC (offset 0) and local MDT (offset +6 h). The hypothesis is chosen ONLY from the
dt response of crossing pairs to the injection (21:30-22:50 UTC); the attenuation tests are then run on that alignment.
Stop rules: (1) crossing-pair change during injection < 3x the 2018-05-20 noise for all attenuation-type measures;
            (2) attenuation-type measures add < 0.05 R^2 over dt for predicting injection pressure (time-block CV).
"""
import glob, json, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from obspy import read

D = Path("data/egs_collab/exp1_s0b"); M = Path("data/egs_collab/meta_exp1")
FS = 48000.768; NKEEP = 960  # first 20 ms
CH_OK = lambda desc: desc in ("PDB", "OT", "PDT", "PSB", "PST", "OB")


def load():
    g = pd.read_csv(M / "Geode_01.txt", sep="\t")
    keep = [i for i, d in enumerate(g.Desc) if CH_OK(d)]
    fm = pd.read_csv(D / "file_map.csv", dtype={"epoch": str})
    fm["t_log"] = pd.to_datetime(fm.time, format="%Y/%m/%d %H:%M:%S")
    rows, arrs = [], []
    for f in sorted(glob.glob(str(D / "dat/*.dat"))):
        ep, cy, fn = Path(f).name.split("_", 2)
        st = read(f, format="SEG2")
        x = np.array([st[i].data[:NKEEP].astype(np.float32) for i in keep])
        t = fm[(fm.epoch == ep) & (fm.file == fn)].t_log
        rows.append(dict(epoch=ep, cytek=int(cy), t=t.iloc[0] if len(t) else pd.NaT)); arrs.append(x)
    return g.iloc[keep].reset_index(drop=True), pd.DataFrame(rows), np.stack(arrs)


def onset(ref):
    e = np.abs(ref); n = np.median(e[:40]) + 1e-12
    k = np.flatnonzero(e > 10 * n)
    return (k[0] if len(k) else -1), e.max() / n


def xcorr_shift(a, b, maxlag=20):
    """delay of b relative to a (samples), parabolic sub-sample."""
    a = a - a.mean(); b = b - b.mean()
    c = np.array([np.dot(a[max(0, -l):len(a) - max(0, l)], b[max(0, l):len(b) - max(0, -l)]) for l in range(-maxlag, maxlag + 1)])
    c /= (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    k = int(np.argmax(c))
    if 0 < k < len(c) - 1:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]; dk = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    else:
        dk = 0.0
    return (k - maxlag + dk), c[k]


def centroid(x):
    w = np.hanning(len(x)); s = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS)
    return float((f * s).sum() / (s.sum() + 1e-12))


def measures(G, meta, X):
    src = pd.read_excel(M / "SigmaV_Channel_Monitoring_Rev_1.0_PetrovMod.xlsx", sheet_name="CASSM_Channels", header=0)
    S = {int(r.CytekCh): np.array([r.Easting_m, r.Northing_m, r.Elev_m], float) for r in src.itertuples()}
    Rpos = G[["Easting_m", "Northing_m", "Elev_m"]].astype(float).values
    E = pd.read_csv(M / "events_164.csv")[["x(m)", "y(m)", "z(m)"]].values
    def nev(a, b):
        ab = b - a; t = np.clip((E - a) @ ab / (ab @ ab), 0, 1); return int((np.linalg.norm(E - (a + t[:, None] * ab), axis=1) < 1).sum())
    base = (meta.t < "2018-05-21").values
    out = []; pairs = []
    for cy in sorted(meta.cytek.unique()):
        idx = np.flatnonzero((meta.cytek == cy).values); bidx = idx[base[idx]]
        for ch in range(X.shape[1]):
            if np.linalg.norm(S[cy] - Rpos[ch]) < 3: continue
            ref = np.median(X[bidx, ch], axis=0); on, snr = onset(ref)
            if on < 0 or on < int(1.2e-3 * FS) or snr < 20 or on + int(12e-3 * FS) > NKEEP: continue
            p0, p1 = on - int(0.2e-3 * FS), on + int(1.0e-3 * FS); c0, c1 = on + int(2e-3 * FS), on + int(12e-3 * FS)
            rP, rC = ref[p0:p1], ref[c0:c1]; rA = np.sqrt(np.mean(rP ** 2)); rF = centroid(rP)
            k = nev(S[cy], Rpos[ch])
            pairs.append(dict(cytek=cy, ch=ch, sensor=G.Sensor[ch], n_events_1m=k, snr=float(snr), onset_ms=on / FS * 1e3))
            for i in idx:
                x = X[i, ch]; sh, _ = xcorr_shift(rP, x[p0:p1]); _, cc = xcorr_shift(rC, x[c0:c1], maxlag=10)
                out.append(dict(cytek=cy, ch=ch, t=meta.t.iloc[i], dt_us=sh / FS * 1e6, dlnA=float(np.log(np.sqrt(np.mean(x[p0:p1] ** 2)) / rA)),
                                dfc=centroid(x[p0:p1]) - rF, dec=1 - cc))
    return pd.DataFrame(out), pd.DataFrame(pairs)


def analyse(df, pairs):
    L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))
    hyd = pd.read_csv(D / "hyd/may24_25_hydraulic_1s.csv", parse_dates=["t"]).set_index("t")
    p = hyd.p_stellar.clip(lower=0)
    df = df.merge(pairs[["cytek", "ch", "n_events_1m"]], on=["cytek", "ch"])
    df["cross"] = df.n_events_1m >= 10
    MEAS = ["dt_us", "dlnA", "dfc", "dec"]
    base = df[df.t < "2018-05-21"]
    noise = base.groupby(["cytek", "ch"])[MEAS].agg(lambda v: 1.4826 * np.median(np.abs(v - np.median(v))))
    P(f"pairs used: {len(pairs)} (crossing >=10 events within 1 m: {int((pairs.n_events_1m >= 10).sum())}); epochs: {df.t.nunique()}")
    P("median baseline noise (robust SD) per measure, all pairs: " + ", ".join(f"{m}={noise[m].median():.3g}" for m in MEAS))
    res = {}
    for name, off in (("UTC", 0), ("local_MDT", 6)):
        d = df[df.t >= "2018-05-24"].copy(); d["tu"] = d.t + pd.Timedelta(hours=off)
        inj = (d.tu >= "2018-05-24 21:30") & (d.tu <= "2018-05-24 22:50")
        pre = (d.tu >= "2018-05-24 19:30") & (d.tu < "2018-05-24 21:30")
        g = []
        for (cy, ch), s in d.groupby(["cytek", "ch"]):
            a, b = s[inj[s.index]], s[pre[s.index]]
            if len(a) < 2 or len(b) < 2: continue
            row = dict(cytek=cy, ch=ch, cross=bool(s.cross.iloc[0]))
            for m in MEAS:
                row[m] = (a[m].median() - b[m].median()) / (noise.loc[(cy, ch), m] + 1e-12)
            g.append(row)
        g = pd.DataFrame(g)
        if g.empty:
            P(f"\n[{name}] no injection-window coverage"); res[name] = None; continue
        P(f"\n[{name}] injection-window change / baseline noise (median |z| over pairs), crossing vs non-crossing; n epochs inj={d[inj].t.nunique()} pre={d[pre].t.nunique()}")
        for m in MEAS:
            P(f"   {m:6s} crossing |z|={g[g.cross][m].abs().median():6.2f} (n={int(g.cross.sum())})   non-crossing |z|={g[~g.cross][m].abs().median():6.2f} (n={int((~g.cross).sum())})")
        res[name] = g
    # choose alignment by dt response of crossing pairs only
    score = {k: (v[v.cross].dt_us.abs().median() if v is not None and len(v) else -1) for k, v in res.items()}
    best = max(score, key=score.get); P(f"\nalignment chosen from dt only: {best} (scores {score})")
    g = res[best]
    att = {m: float(g[g.cross][m].abs().median()) for m in ["dlnA", "dfc", "dec"]}
    stop1 = all(v < 3 for v in att.values())
    P(f"stop rule 1 (all attenuation-type |z| < 3 on crossing pairs): {'STOP' if stop1 else 'pass'}  {att}")
    # incremental R2: pressure ~ dt-PC1 vs + attenuation PCs, time-block CV
    off = 0 if best == "UTC" else 6
    d = df[(df.t >= "2018-05-24") & df.cross].copy(); d["tu"] = d.t + pd.Timedelta(hours=off)
    piv = {m: d.pivot_table(index="tu", columns=["cytek", "ch"], values=m) for m in MEAS}
    tt = piv["dt_us"].index; cover = (tt >= p.index.min()) & (tt <= p.index.max())
    y = p.reindex(tt[cover], method="nearest", tolerance=pd.Timedelta("60s")).values
    def pc1(A):
        A = A.loc[tt[cover]].dropna(axis=1, thresh=int(0.8 * cover.sum())).apply(lambda c: c.fillna(c.median()))
        Z = (A - A.mean()) / (A.std() + 1e-12); u, s, vt = np.linalg.svd(Z.values, full_matrices=False); return u[:, 0] * s[0]
    ok = ~np.isnan(y)
    Xdt = np.column_stack([pc1(piv["dt_us"])])[ok]; Xatt = np.column_stack([pc1(piv[m]) for m in ["dlnA", "dfc", "dec"]])[ok]; y = y[ok]
    def cv_r2(X, y, k=5):
        n = len(y); fold = np.arange(n) * k // n; pred = np.zeros(n)
        for f in range(k):
            tr, te = fold != f, fold == f
            A = np.column_stack([np.ones(tr.sum()), X[tr]]); w = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ w
        return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    r_dt = cv_r2(Xdt, y); r_all = cv_r2(np.column_stack([Xdt, Xatt]), y); r_att = cv_r2(Xatt, y)
    stop2 = (r_all - r_dt) < 0.05
    P(f"time-block CV R^2 for injection pressure (n={len(y)} epochs): dt only {r_dt:.3f}; attenuation only {r_att:.3f}; dt+attenuation {r_all:.3f}; increment {r_all - r_dt:+.3f}")
    P(f"stop rule 2 (increment < 0.05): {'STOP' if stop2 else 'pass'}")
    P(f"\nS0b VERDICT: {'NO-GO' if (stop1 or stop2) else 'GO to S0c'}")
    Path("results").mkdir(exist_ok=True)
    Path("results/egs_exp1_s0b.log").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        G, meta, X = load(); print("loaded", X.shape, flush=True)
        df, pairs = measures(G, meta, X)
        df.to_parquet(D / "measures.parquet") if False else df.to_csv(D / "measures.csv", index=False)
        pairs.to_csv(D / "pairs.csv", index=False); print("measures", len(df), "pairs", len(pairs))
    elif sys.argv[1] == "analyse":
        analyse(pd.read_csv(D / "measures.csv", parse_dates=["t"]), pd.read_csv(D / "pairs.csv"))


# ---------------------------------------------------------------- S0b-2 (rules fixed in docs §8 "S0b-2 预先规定")
def s0b2():
    D2 = D
    df = pd.read_csv(D2 / "measures.csv", parse_dates=["t"]); pairs = pd.read_csv(D2 / "pairs.csv")
    df = df.merge(pairs[["cytek", "ch", "n_events_1m"]], on=["cytek", "ch"]); df = df[df.n_events_1m >= 10]
    MEAS = ["dt_us", "dlnA", "dfc", "dec"]
    base = df[df.t < "2018-05-21"]
    sd = base.groupby(["cytek", "ch"])[MEAS].agg(lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))) + 1e-12
    hyd = pd.read_csv(D2 / "hyd/may24_25_hydraulic_1s.csv", parse_dates=["t"]).drop_duplicates("t").set_index("t").p_stellar.clip(lower=0)
    L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))

    def zstat(d, t0, t1, tb0, tb1):
        """mean over measures of median_pairs |median(resp) - median(base)| / sd"""
        out = {}
        for m in MEAS:
            zs = []
            for (cy, ch), s in d.groupby(["cytek", "ch"]):
                a = s[(s.tt >= t0) & (s.tt <= t1)][m]; b = s[(s.tt >= tb0) & (s.tt < tb1)][m]
                if len(a) >= 2 and len(b) >= 2: zs.append(abs(a.median() - b.median()) / sd.loc[(cy, ch), m])
            out[m] = float(np.median(zs)) if zs else np.nan
        return out

    # (1) time zone from 2018-05-25 only
    inj = [("2018-05-25 14:30", "2018-05-25 15:45"), ("2018-05-25 20:00", "2018-05-25 21:15")]
    score = {}
    for name, off in (("UTC", 0), ("local_MDT", 6)):
        d = df[(df.t >= "2018-05-25") & (df.t < "2018-05-26")].copy(); d["tt"] = d.t + pd.Timedelta(hours=off)
        zz = []
        for a, b in inj:
            t0, t1 = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta("30min")
            z = zstat(d, t0, t1, t0 - pd.Timedelta("2h"), t0); zz.append(z)
            P(f"[{name}] injection {a}-{b} UTC: " + ", ".join(f"{m}={v:.2f}" for m, v in z.items()))
        score[name] = float(np.nanmean([np.nanmean(list(z.values())) for z in zz]))
    hi, lo = sorted(score, key=score.get, reverse=True)
    decided = score[hi] >= 2 * score[lo]
    P(f"time-zone scores {score} -> {'DECIDED: ' + hi if decided else 'UNRESOLVED'}")
    if not decided:
        P("S0b-2 VERDICT: NO-GO (cannot align CASSM with hydraulics)"); Path("results/egs_exp1_s0b2.log").write_text("\n".join(L) + "\n"); return
    off = 0 if hi == "UTC" else 6

    # (2) rule 1 on 2018-05-24 with null from 2018-05-20
    d24 = df[(df.t >= "2018-05-24") & (df.t < "2018-05-25")].copy(); d24["tt"] = d24.t + pd.Timedelta(hours=off)
    t0, t1 = pd.Timestamp("2018-05-24 21:30"), pd.Timestamp("2018-05-24 22:50") + pd.Timedelta("30min")
    z24 = zstat(d24, t0, t1, t0 - pd.Timedelta("2h"), t0)
    d20 = base.copy(); d20["tt"] = d20.t; rng = np.random.default_rng(0)
    tmin, tmax = d20.tt.min() + pd.Timedelta("2h"), d20.tt.max() - pd.Timedelta("110min")
    null = []
    for _ in range(200):
        s0 = tmin + (tmax - tmin) * rng.random()
        null.append(zstat(d20, s0, s0 + pd.Timedelta("110min"), s0 - pd.Timedelta("2h"), s0))
    null = pd.DataFrame(null)
    P(f"\nrule 1, 2018-05-24 injection (+30 min) vs 2 h before, alignment {hi}:")
    r1 = {}
    for m in MEAS:
        q95 = null[m].quantile(0.95); r1[m] = bool(z24[m] >= 3 and z24[m] > q95)
        P(f"   {m:6s} z={z24[m]:7.2f}  null95={q95:7.2f}  pass={r1[m]}")
    stop1 = not any(r1[m] for m in ["dlnA", "dfc", "dec"])
    P(f"rule 1: {'STOP' if stop1 else 'pass'} (attenuation-type measures passing: {[m for m in ['dlnA','dfc','dec'] if r1[m]]})")

    # (3) rule 2 on 2018-05-24: injection pressure ~ dt-PC1 (+ attenuation PCs), time-block CV
    d24["et"] = d24.tt.dt.floor("10min")
    cov = (d24.tt >= hyd.index.min()) & (d24.tt <= hyd.index.max())
    piv = {m: d24[cov].pivot_table(index="et", columns=["cytek", "ch"], values=m) for m in MEAS}
    idx = piv["dt_us"].index
    y = hyd.reindex(idx + pd.Timedelta("5min"), method="nearest", tolerance=pd.Timedelta("120s")).values
    def pc1(A):
        A = A.reindex(idx); A = A.loc[:, A.notna().mean() > 0.8].apply(lambda c: c.fillna(c.median()))
        Z = ((A - A.mean()) / (A.std() + 1e-12)).values; u, s, vt = np.linalg.svd(Z, full_matrices=False); return u[:, 0] * s[0]
    ok = ~np.isnan(y)
    Xdt = pc1(piv["dt_us"])[ok][:, None]; Xat = np.column_stack([pc1(piv[m]) for m in ["dlnA", "dfc", "dec"]])[ok]; yy = y[ok]
    def cv(X, y, k=5):
        n = len(y); f = np.arange(n) * k // n; pr = np.zeros(n)
        for j in range(k):
            tr, te = f != j, f == j
            w = np.linalg.lstsq(np.column_stack([np.ones(tr.sum()), X[tr]]), y[tr], rcond=None)[0]
            pr[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ w
        return 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    r_dt, r_at, r_all = cv(Xdt, yy), cv(Xat, yy), cv(np.column_stack([Xdt, Xat]), yy)
    stop2 = (r_all - r_dt) < 0.05
    P(f"\nrule 2 (n={len(yy)} 10-min bins on 2018-05-24): CV R^2 dt {r_dt:.3f}; attenuation {r_at:.3f}; both {r_all:.3f}; increment {r_all - r_dt:+.3f} -> {'STOP' if stop2 else 'pass'}")
    # descriptive: persistence on 2018-05-25 (median over crossing pairs, hourly)
    d25 = df[(df.t >= "2018-05-24") & (df.t < "2018-05-26")].copy(); d25["tt"] = d25.t + pd.Timedelta(hours=off)
    hr = d25.set_index("tt")[MEAS].resample("1h").median()
    hr["p_max"] = hyd.resample("1h").max().reindex(hr.index)
    P("\n(descriptive) hourly medians, crossing pairs, aligned time:\n" + hr.loc["2018-05-24 18:00":].round(4).to_string())
    P(f"\nS0b-2 VERDICT: {'NO-GO' if (stop1 or stop2) else 'GO to S0c'}")
    Path("results/egs_exp1_s0b2.log").write_text("\n".join(L) + "\n")


if __name__ == "__main__" and sys.argv[1] == "s0b2":
    s0b2()
