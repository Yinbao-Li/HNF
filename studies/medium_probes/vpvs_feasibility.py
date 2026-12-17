#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feasibility of a Vp/Vs time series at Ridgecrest from automatic picks (go / no-go before downloading months).

Per associated event, a Wadati fit over stations with both P and S, (tS − tP) = (k − 1)(tP − t0), gives k = Vp/Vs
without needing the origin time. From the 12 h of 2019-07-06 we measure, per picker: the event-level scatter of k
(robust σ) and the yield of valid estimates per catalog event (by magnitude). The SCSN relocated catalog then gives
expected weekly counts before and after the mainshock, hence the minimum detectable weekly change 2σ/√N.

  python studies/medium_probes/vpvs_feasibility.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSOC = ROOT / "outputs/ridgecrest/assoc"
GC = ROOT / "data/ridgecrest/reference/sc_1981_2025_1d_3d_gc_soda_noqb_10_1_SCSN.gc"
OUT = ROOT / "outputs/vpvs/feasibility.json"
PICKERS = ["imp", "pn_aug", "eqt_aug", "PhaseNet_STEAD", "EQT_STEAD", "analyst"]
MIN_STA = 4
MAG_BINS = [-1, 1.0, 1.5, 2.0, 2.5, 3.0, 9]


def wadati(assign: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev, g in assign.groupby("event_idx"):
        p = g[g.phase == "P"].groupby("station").time.first()
        s = g[g.phase == "S"].groupby("station").time.first()
        both = p.index.intersection(s.index)
        if len(both) < MIN_STA:
            continue
        tp, ts = p[both].values, s[both].values
        x = tp - tp.min()
        y = ts - tp
        if np.ptp(x) < 0.5:
            continue
        a = np.vstack([x, np.ones_like(x)]).T
        coef, res, *_ = np.linalg.lstsq(a, y, rcond=None)
        dof = len(x) - 2
        sig = np.sqrt(res[0] / dof) if dof > 0 and len(res) else np.nan
        se = sig / np.sqrt(((x - x.mean()) ** 2).sum()) if dof > 0 else np.nan
        rows.append({"event_idx": ev, "k": 1.0 + coef[0], "k_se": se, "n_sta": len(both), "fit_rms": sig})
    return pd.DataFrame(rows)


def load_gc():
    cols = ["yr", "mo", "dy", "hr", "mi", "sc", "id", "lat", "lon", "dep", "mag"]
    df = pd.read_csv(GC, sep=r"\s+", header=None, usecols=range(11), names=cols)
    df["t"] = pd.to_datetime(dict(year=df.yr, month=df.mo, day=df.dy, hour=df.hr, minute=df.mi)) + \
        pd.to_timedelta(df.sc, unit="s")
    return df


def main():
    gc = load_gc()
    ev0 = pd.read_csv(ASSOC / "imp_events.csv")
    lat0, lat1 = ev0.latitude.quantile([0.02, 0.98])
    lon0, lon1 = ev0.longitude.quantile([0.02, 0.98])
    reg = gc[(gc.lat.between(lat0, lat1)) & (gc.lon.between(lon0, lon1))]
    win = reg[(reg.t >= "2019-07-06 08:00") & (reg.t < "2019-07-06 20:00")]
    n_cat_bin = np.histogram(win.mag, MAG_BINS)[0]

    weeks = pd.date_range("2018-07-02", "2020-12-28", freq="W-MON")
    wk_counts = np.stack([np.histogram(reg[(reg.t >= a) & (reg.t < b)].mag, MAG_BINS)[0]
                          for a, b in zip(weeks[:-1], weeks[1:])])
    pre = (weeks[1:] <= "2019-07-04 17:00")  # whole week before the M6.4 foreshock
    post_1y = (weeks[:-1] >= "2019-07-15") & (weeks[:-1] < "2020-07-06")

    report = {"region": [lat0, lat1, lon0, lon1], "catalog_events_in_window_by_mag": n_cat_bin.tolist(),
              "mag_bins": MAG_BINS, "pickers": {}}
    for name in PICKERS:
        f = ASSOC / f"{name}_assign.csv"
        if not f.exists():
            continue
        assign = pd.read_csv(f)
        evs = pd.read_csv(ASSOC / f"{name}_events.csv")
        w = wadati(assign)
        w = w[(w.k > 1.4) & (w.k < 2.2)]
        med = float(np.median(w.k))
        rsd = float(1.4826 * np.median(np.abs(w.k - med)))
        # magnitude of matched catalog event for yield; unmatched events get no magnitude
        m = evs.set_index("idx").reindex(w.event_idx)
        t_ev = pd.to_datetime(m["time"].values, unit="s")
        mags = []
        for t in t_ev:
            d = (win.t - t).abs()
            j = d.idxmin() if len(d) else None
            mags.append(win.mag[j] if j is not None and d[j] < pd.Timedelta(seconds=3) else np.nan)
        mags = np.asarray(mags, dtype=float)
        n_bin = np.histogram(mags[np.isfinite(mags)], MAG_BINS)[0]
        yld = np.where(n_cat_bin > 0, n_bin / np.maximum(n_cat_bin, 1), 0.0)
        n_wk = wk_counts @ yld
        n_pre_total = float(n_wk[pre].sum())
        n_post_wk = float(np.median(n_wk[post_1y]))
        n_pre_wk = float(np.median(n_wk[pre]))
        mdc = lambda n: float(200 * rsd / med / np.sqrt(max(n, 1e-9)))  # 2σ, percent of k
        report["pickers"][name] = {
            "n_events_valid": int(len(w)), "n_matched_catalog": int(np.isfinite(mags).sum()),
            "k_median": med, "k_robust_sd": rsd, "median_n_sta": float(w.n_sta.median()),
            "yield_by_mag": yld.round(3).tolist(),
            "expected_per_week_pre_median": n_pre_wk, "expected_pre_total_12mo": n_pre_total,
            "expected_per_week_post_1y_median": n_post_wk,
            "min_detectable_pct_pre_total": mdc(n_pre_total),
            "min_detectable_pct_post_week": mdc(n_post_wk),
            "min_detectable_pct_post_month": mdc(4 * n_post_wk),
        }
        r = report["pickers"][name]
        print(f"{name:15s} valid={r['n_events_valid']:4d} k={med:.3f}±{rsd:.3f} sta={r['median_n_sta']:.0f} | "
              f"N/wk pre={n_pre_wk:.1f} post={n_post_wk:.1f} | 2σ: pre(12mo)={r['min_detectable_pct_pre_total']:.2f}% "
              f"post wk={r['min_detectable_pct_post_week']:.2f}% mo={r['min_detectable_pct_post_month']:.2f}%", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"catalog in 12 h window by mag {MAG_BINS}: {n_cat_bin.tolist()}")
    print("weekly catalog counts (all mags) pre median", int(np.median(wk_counts[pre].sum(1))),
          "post-1y median", int(np.median(wk_counts[post_1y].sum(1))))


if __name__ == "__main__":
    main()
