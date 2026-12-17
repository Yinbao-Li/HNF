#!/usr/bin/env python3
"""Power analysis for a Ridgecrest before/after x crossing/non-crossing difference-in-differences
(docs/medium_probes/NATURAL_EXPERIMENT_FEASIBILITY.md). Uses only pre-2019 STEAD data already extracted
(results/medium_probe/s1_envelopes.npz: SoCal box, M>=2, 20-120 km; #2/#5 cells excluded).

Observable per trace and band: coda decay rate b_c (1/s) from late coda, Aki single-backscatter form
  ln E(t) + 2 ln t = c - b_c t,   t = lapse time = r_hypo/3.5 + tau,  tau in [5, 30] s after S,
noise-subtracted, using only bins with E >= 4 x noise, >= 10 s of usable coda. Qc = 2 pi f / b_c, so a
fractional change in Qc is (to first order) the same fractional change in b_c.

Noise: residual of b_c after station fixed effects + log-distance + magnitude terms; the event
random-effect share (ICC) is estimated from events recorded at several stations.

DiD estimator per station: (post_cross - pre_cross) - (post_ctrl - pre_ctrl), pooled by inverse
variance over stations; event clustering inflates variance by a design effect. Minimum detectable
effect (MDE) = 2.8 x SE (80% power, two-sided alpha = 0.05), reported as % of the mean b_c.
Post-event trace counts are not available locally, so they are scenarios.
Crossing geometry uses an approximate straight-line trace of the 2019 Mw 7.1 rupture (stated below).
"""
import json, sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")

RC_STATIONS = ["CCC", "CLC", "DAW", "DTP", "JRC2", "LRL", "MPM", "SLA", "SRT", "TOW2", "WBM", "WBS",
               "WCS2", "WHF", "WLH2", "WMF", "WOR", "WRC2"]
# Approximate Mw 7.1 surface rupture as one straight segment (NW end, SE end), lat/lon.
RUPTURE = ((35.95, -117.80), (35.60, -117.40))
DAMAGE_KM = 5.0  # sources this close to the rupture count as "in the damage zone" (crossing arm)
BANDS = [(2, 4), (4, 8), (8, 16)]


def xy(lat, lon):
    return np.column_stack([(np.asarray(lon) + 117.6) * 111.32 * np.cos(np.radians(35.77)), (np.asarray(lat) - 35.77) * 110.57])


def seg_intersect(p1, p2, q1, q2):
    def orient(a, b, c):
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    return (orient(p1, p2, q1) != orient(p1, p2, q2)) & (orient(q1, q2, p1) != orient(q1, q2, p2))


def dist_to_seg(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def coda_decay(env, noise, r, t0, dt, band_i):
    tt = t0 + dt * (np.arange(env.shape[2]) + 0.5)
    m = (tt >= 5) & (tt <= 30)
    E = env[:, band_i, :][:, m].astype(np.float64)
    tau = tt[m]
    N = noise[:, band_i].astype(np.float64)[:, None] * dt
    good = E >= 4 * N
    lapse = r[:, None] / 3.5 + tau[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.log(np.where(good, E - N, np.nan)) + 2 * np.log(lapse)
    b = np.full(len(r), np.nan)
    span = np.where(good, tau[None, :], np.nan)
    ok = (good.sum(1) >= 20) & ((np.nanmax(span, 1) - np.nanmin(span, 1)) >= 10)
    for i in np.nonzero(ok)[0]:
        g = good[i]
        b[i] = -np.polyfit(lapse[i, g], y[i, g], 1)[0]
    return b


def main():
    Z = np.load("results/medium_probe/s1_envelopes.npz")
    meta = pd.read_csv("results/medium_probe/s1_envelopes_meta.csv")
    r = np.hypot(meta.source_distance_km.values, meta.source_depth_km.fillna(8).values)
    a, b = xy(*RUPTURE[0]), xy(*RUPTURE[1])
    src, rcv = xy(meta.source_latitude, meta.source_longitude), xy(meta.receiver_latitude, meta.receiver_longitude)
    cross = seg_intersect(src, rcv, a[0], b[0]) | (dist_to_seg(src, a[0], b[0]) <= DAMAGE_KM)
    at_rc = (meta.network_code.values == "CI") & meta.receiver_code.isin(RC_STATIONS).values
    out = {"rupture_approx": RUPTURE, "damage_km": DAMAGE_KM, "bands": {}}
    print(f"STEAD M>=2 traces at the 18 Ridgecrest stations: {at_rc.sum()} "
          f"(crossing/in-zone {int((at_rc & cross).sum())}, control {int((at_rc & ~cross).sum())})")
    for bi, (lo, hi) in enumerate(BANDS):
        bc = coda_decay(Z["env"], Z["noise"], r, float(Z["t0"]), float(Z["dt"]), bi)
        d = meta.assign(bc=bc, lr=np.log(r / 50), cross=cross, at_rc=at_rc)
        d = d[np.isfinite(d.bc) & (d.bc > 0) & (d.bc < 1.5)]
        # residual after station FE + log r + magnitude (fit on all SoCal stations for stability)
        X = pd.get_dummies(d.receiver_code, drop_first=False).astype(float)
        X["lr"] = d.lr; X["mag"] = d.source_magnitude
        beta, *_ = np.linalg.lstsq(X.values, d.bc.values, rcond=None)
        d["res"] = d.bc.values - X.values @ beta
        sd = d.res.std()
        # event ICC: variance of event means (events with >= 3 traces) vs within-event
        g = d.groupby("source_id").res
        ev = g.agg(["mean", "size", "var"]); ev = ev[ev["size"] >= 3]
        within = np.average(ev["var"], weights=ev["size"] - 1)
        between = max(ev["mean"].var() - within / ev["size"].mean(), 0)
        icc = between / (between + within)
        mean_bc = d.bc.mean()
        R = d[d.at_rc]
        n_pre_x = R[R.cross].groupby("receiver_code").size()
        n_pre_c = R[~R.cross].groupby("receiver_code").size()
        sd_rc = R.res.std()
        print(f"\n== band {lo}-{hi} Hz: usable traces {len(d)} (Ridgecrest stations {len(R)}); mean b_c={mean_bc:.3f} 1/s "
              f"(Qc~{2*np.pi*np.sqrt(lo*hi)/mean_bc:.0f}); residual SD all={sd:.3f}, at RC stations={sd_rc:.3f} "
              f"({100*sd_rc/mean_bc:.0f}% of mean per trace); event ICC={icc:.2f}")
        print(f"   pre-event counts per station (cross / ctrl): " +
              ", ".join(f"{s}:{n_pre_x.get(s,0)}/{n_pre_c.get(s,0)}" for s in RC_STATIONS if n_pre_x.get(s, 0) + n_pre_c.get(s, 0) > 0))
        rows = []
        for post_x in (20, 100, 500):          # post-event crossing traces per station (aftershocks, 1-3 months)
            for post_c in (5, 20, 100):        # post-event control traces per station
                deff = 1 + icc * 3             # aftershocks seen at several stations: crude design effect (~4 stations/event)
                inv = 0.0
                for s in RC_STATIONS:
                    nx, nc = n_pre_x.get(s, 0), n_pre_c.get(s, 0)
                    if nx < 5 or nc < 5:
                        continue
                    var = sd_rc ** 2 * deff * (1 / nx + 1 / nc + 1 / post_x + 1 / post_c)
                    inv += 1 / var
                se = np.sqrt(1 / inv) if inv > 0 else np.nan
                mde = 2.8 * se / mean_bc * 100
                rows.append(dict(post_cross=post_x, post_ctrl=post_c, n_stations=int(sum((n_pre_x.get(s, 0) >= 5) and (n_pre_c.get(s, 0) >= 5) for s in RC_STATIONS)),
                                 se=float(se), mde_pct=float(mde)))
                print(f"   post per station cross={post_x:4d} ctrl={post_c:4d}: stations used {rows[-1]['n_stations']}, "
                      f"MDE (80% power) = {mde:5.1f}% change in b_c (=Qc)")
        out["bands"][f"{lo}-{hi}"] = dict(mean_bc=float(mean_bc), sd_all=float(sd), sd_rc=float(sd_rc), icc=float(icc),
                                          pre_cross=n_pre_x.to_dict(), pre_ctrl=n_pre_c.to_dict(), scenarios=rows)
    json.dump(out, open("results/medium_probe/ridgecrest_did_power.json", "w"), indent=1, default=str)
    print("\nsaved results/medium_probe/ridgecrest_did_power.json")


if __name__ == "__main__":
    main()
