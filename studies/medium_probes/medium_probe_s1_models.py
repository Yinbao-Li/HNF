#!/usr/bin/env python3
"""Medium probe S1: model form + parameter count on real SoCal data (blind to #2/#5).

Observable per trace and band: y = log(E_w / E_last), w = 0..2, from noise-corrected window
energies after the S onset (windows 0-4, 4-10, 10-18, 18-30 s). Source x site energy cancels.

Models (lapse time t = r_hypo / v + tau, tau = time after the observed S onset):
  Qc        : classical coda, E ~ t^-2 e^{-b t}; free log offset c for window 0 (direct excess). k=2 (b, c)
  RT3D_g    : 3D isotropic radiative transfer (Paasschens 1997), b = 0.                      k=1 (g0)
  RT3D_gb   : 3D RT, scattering g0 + intrinsic b.                                              k=2
  RT3D_gbv  : 3D RT with free effective velocity v (proxy for depth-dependent v).             k=3
  RT2D_gb   : 2D RT exact solution (form sweep, principle I).                                  k=2
  EMP0/EMP1 : empirical controls, log-ratios constant / linear in log r (k=3 / 6). No physics:
              the RT models must beat these to claim they explain the coda.
  *_c       : same RT model + free log offset c on window 0 (mean radiation-pattern / site bias of
              the direct S; g0 then has to come from the distance dependence, not the level).  k+1
Likelihood: multivariate Gaussian on the 3-vector of log-ratios, covariance re-estimated from
residuals (2 passes). Selection: AIC/BIC on all data + event-split two-fold held-out NLL.
Gate (design doc S1): if Qc is not worse than the RT (g0, b) models on held-out data, the separation adds nothing.

  PYTHONPATH=. python studies/medium_probes/medium_probe_s1_models.py
"""
import argparse, json, zlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

WINDOWS = [(0, 4), (4, 10), (10, 18), (18, 30)]
DTI = 0.05  # integration step (s)
V0 = 3.5


def _tgrid(r, v):
    tS = r / v
    taus = [np.arange(t0 + DTI / 2, t1, DTI) for t0, t1 in WINDOWS]
    return tS, [tS[:, None] + tt[None, :] for tt in taus]


def energies(model, p, r):
    """Window energies (N, 4) up to a common factor."""
    if model.endswith("_c"):  # nuisance: mean log bias of the direct window (radiation/site of direct S)
        E = energies(model[:-2], p[:-1], r)
        E[:, 0] *= np.exp(p[-1])
        return E
    if model == "Qc":
        b, c = p
        _, ts = _tgrid(r, V0)
        E = np.stack([np.sum(t ** -2.0 * np.exp(-b * t), 1) * DTI for t in ts], 1)
        E[:, 0] *= np.exp(c)
        return E
    if model == "RT3D_g":
        g0, b, v = p[0], 0.0, V0
    elif model in ("RT3D_gb", "RT2D_gb"):
        g0, b, v = p[0], p[1], V0
    else:
        g0, b, v = p
    tS, ts = _tgrid(r, v)
    out = []
    for t in ts:
        q = np.clip(1 - (r[:, None] / (v * t)) ** 2, 1e-12, 1)
        if model.startswith("RT2D"):
            e = g0 / (2 * np.pi * v * t) / np.sqrt(q) * np.exp(g0 * v * t * (np.sqrt(q) - 1))
        else:
            x = g0 * v * t * q ** 0.75
            e = q ** 0.125 * (3 * g0 / (4 * np.pi * v * t)) ** 1.5 * np.exp(x - g0 * v * t) * np.sqrt(1 + 2.026 / np.maximum(x, 1e-9))
        out.append(np.sum(e * np.exp(-b * t), 1) * DTI)
    E = np.stack(out, 1)
    geo = 2 * np.pi * r if model.startswith("RT2D") else 4 * np.pi * r ** 2 * v
    E[:, 0] += np.exp(-(g0 * v + b) * tS) / geo
    return E


SPEC = {  # (init grid in log space, lower, upper) per param
    "Qc": ([[0.01, 0.05, 0.2], [0.0, 2.0]], [1e-4, -10], [2.0, 10]),
    "RT3D_g": ([[0.003, 0.03, 0.1]], [1e-4], [1.0]),
    "RT3D_gb": ([[0.003, 0.03], [0.01, 0.1]], [1e-4, 1e-4], [1.0, 2.0]),
    "RT2D_gb": ([[0.003, 0.03], [0.01, 0.1]], [1e-4, 1e-4], [1.0, 2.0]),
    "RT3D_gbv": ([[0.003, 0.03], [0.01, 0.1], [3.5]], [1e-4, 1e-4, 2.5], [1.0, 2.0, 4.5]),
}
for _m in ("RT3D_gb", "RT3D_gbv", "RT2D_gb"):
    _i, _lo, _hi = SPEC[_m]
    SPEC[_m + "_c"] = (_i + [[0.0]], _lo + [-10], _hi + [10])
LOGP = {"Qc": [True, False], "RT3D_gb_c": [True, True, False], "RT3D_gbv_c": [True, True, True, False],
        "RT2D_gb_c": [True, True, False]}  # which params are optimised in log space


def _X(model, r):
    return np.ones((len(r), 1)) if model == "EMP0" else np.column_stack([np.ones(len(r)), np.log(r / 50.0)])


def pred(model, theta, r):
    if model.startswith("EMP"):
        return _X(model, r) @ np.asarray(theta).reshape(-1, 3)
    E = energies(model, theta, r)
    return np.log(E[:, :-1] / E[:, -1:])


def to_theta(model, x):
    lg = LOGP.get(model, [True] * len(x))
    return [np.exp(v) if l else v for v, l in zip(x, lg)]


def fit(model, r, Y, n_pass=2):
    if model.startswith("EMP"):  # empirical controls: per-window constant (EMP0) or + slope in log r (EMP1)
        B = np.linalg.lstsq(_X(model, r), Y, rcond=None)[0]
        return list(B.ravel()), np.cov((_X(model, r) @ B - Y).T)
    inits, lo, hi = SPEC[model]
    lg = LOGP.get(model, [True] * len(lo))
    tr = lambda v, l: np.log(v) if l else v
    lo_x = [tr(v, l) for v, l in zip(lo, lg)]
    hi_x = [tr(v, l) for v, l in zip(hi, lg)]
    C = np.cov(Y.T)
    best = None
    for _ in range(n_pass):
        Linv = np.linalg.inv(np.linalg.cholesky(C))
        res = lambda x: ((pred(model, to_theta(model, x), r) - Y) @ Linv.T).ravel()
        grid = np.array(np.meshgrid(*inits)).reshape(len(inits), -1).T
        cand = [least_squares(res, [tr(v, l) for v, l in zip(g, lg)], bounds=(lo_x, hi_x), x_scale="jac")
                for g in grid] + ([least_squares(res, best.x, bounds=(lo_x, hi_x))] if best is not None else [])
        best = min(cand, key=lambda s: s.cost)
        R = pred(model, to_theta(model, best.x), r) - Y
        C = np.cov(R.T)
    return to_theta(model, best.x), C


def nll(model, theta, C, r, Y):
    R = pred(model, theta, r) - Y
    Ci = np.linalg.inv(C)
    return 0.5 * (np.einsum("ni,ij,nj->n", R, Ci, R) + np.log(np.linalg.det(C)) + 3 * np.log(2 * np.pi))


def build(env, noise, meta, band, dt, t0, snr_min):
    k = lambda tau: int(round((tau - t0) / dt))
    E = np.stack([env[:, band, k(a):k(b)].astype(np.float64).sum(1) * dt for a, b in WINDOWS], 1)
    Nn = np.stack([noise[:, band].astype(np.float64) * (b - a) for a, b in WINDOWS], 1)
    ok = np.isfinite(E).all(1) & np.isfinite(noise[:, band]) & (noise[:, band] > 0)
    with np.errstate(invalid="ignore"):
        ok &= (E >= snr_min * Nn).all(1)
    Ec = np.where(ok[:, None], E - Nn, 1.0)
    Y = np.log(Ec[:, :-1] / Ec[:, -1:])
    r = np.hypot(meta.source_distance_km.values, meta.source_depth_km.values)
    return ok & np.isfinite(Y).all(1) & np.isfinite(r), r, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="results/medium_probe/s1_envelopes.npz")
    ap.add_argument("--snr-min", type=float, default=4.0, help="last-window energy / noise energy (4 = amplitude x2)")
    ap.add_argument("--max-n", type=int, default=20000)
    ap.add_argument("--out", default="results/medium_probe/s1_models.json")
    a = ap.parse_args()
    Z = np.load(a.env)
    meta = pd.read_csv(a.env.replace(".npz", "_meta.csv"))
    fold = np.array([zlib.crc32(str(s).encode()) % 2 for s in meta.source_id])
    rng = np.random.default_rng(0)
    out = []
    models = ["Qc", "RT3D_g", "RT3D_gb", "RT3D_gbv", "RT2D_gb", "RT3D_gb_c", "RT3D_gbv_c", "RT2D_gb_c", "EMP0", "EMP1"]
    for bi, (blo, bhi) in enumerate(Z["bands"]):
        ok, r, Y = build(Z["env"], Z["noise"], meta, bi, float(Z["dt"]), float(Z["t0"]), a.snr_min)
        for dname, (dmin, dmax) in {"20-80 km (main)": (20, 80), "80-120 km (sens.)": (80, 120)}.items():
            sel = np.nonzero(ok & (meta.source_distance_km.values >= dmin) & (meta.source_distance_km.values < dmax))[0]
            n_avail = int((meta.source_distance_km.between(dmin, dmax, inclusive="left")).sum())
            if len(sel) > a.max_n:
                sel = np.sort(rng.choice(sel, a.max_n, replace=False))
            print(f"\n== band {blo}-{bhi} Hz, {dname}: N={len(sel)} (of {n_avail} with distance in range; "
                  f"{len(np.unique(meta.source_id.values[sel]))} events, {meta.loc[sel, 'receiver_code'].nunique()} stations)", flush=True)
            rr, YY, ff = r[sel], Y[sel], fold[sel]
            ev = meta.source_id.values[sel]
            res = {}
            per_trace = {}
            for m in models:
                th, C = fit(m, rr, YY)
                k = len(th)
                L = nll(m, th, C, rr, YY).sum()
                ho = np.zeros(len(sel))
                for f in (0, 1):
                    th_f, C_f = fit(m, rr[ff == f], YY[ff == f])
                    ho[ff != f] = nll(m, th_f, C_f, rr[ff != f], YY[ff != f])
                per_trace[m] = ho
                res[m] = dict(theta=[float(x) for x in th], k=k, AIC=float(2 * L + 2 * k),
                              BIC=float(2 * L + k * np.log(YY.size)), heldout_nll_per_trace=float(ho.mean()),
                              resid_sd=[float(s) for s in np.sqrt(np.diag(C))])
                print(f"  {m:10s} k={k} theta={np.round(th, 4)}  AIC={res[m]['AIC']:.0f}  BIC={res[m]['BIC']:.0f}  "
                      f"held-out NLL/trace={ho.mean():.4f}  resid sd={np.round(np.sqrt(np.diag(C)), 2)}", flush=True)
            # paired event-bootstrap of held-out NLL differences vs RT3D_gb
            ue, inv = np.unique(ev, return_inverse=True)
            cmp = {}
            for base in ("RT3D_gb", "RT3D_gb_c"):
                for m in models:
                    if m == base:
                        continue
                    d = per_trace[m] - per_trace[base]  # >0: base better
                    s_ev = np.bincount(inv, d); n_ev = np.bincount(inv)
                    bs = []
                    for _ in range(500):
                        w = np.bincount(rng.integers(0, len(ue), len(ue)), minlength=len(ue))
                        bs.append((w * s_ev).sum() / (w * n_ev).sum())
                    lo_, hi_ = np.percentile(bs, [2.5, 97.5])
                    cmp[f"{m} - {base}"] = dict(mean=float(d.mean()), ci95=[float(lo_), float(hi_)])
                    if m in ("Qc", "RT3D_gb_c", "RT2D_gb_c", "RT3D_gbv_c", "EMP0", "EMP1") or base == "RT3D_gb":
                        print(f"  held-out dNLL/trace ({m} - {base}) = {d.mean():+.4f}  95% CI [{lo_:+.4f}, {hi_:+.4f}]", flush=True)
            # Lin & Jordan-style split: fraction of total S attenuation due to scattering at band centre
            g0, b = res["RT3D_gb_c"]["theta"][:2]
            fc = np.sqrt(blo * bhi)
            Qs_inv, Qi_inv = g0 * V0 / (2 * np.pi * fc), b / (2 * np.pi * fc)
            res["RT3D_gb_c"].update(Qsc=float(1 / Qs_inv), Qi=float(1 / Qi_inv), scat_frac=float(Qs_inv / (Qs_inv + Qi_inv)))
            print(f"  RT3D_gb_c at fc={fc:.1f} Hz: Qsc={1/Qs_inv:.0f}  Qi={1/Qi_inv:.0f}  scattering fraction of 1/Q = {Qs_inv/(Qs_inv+Qi_inv):.2f}", flush=True)
            out.append(dict(band=f"{blo}-{bhi}", dist=dname, N=len(sel), n_avail=n_avail, models=res, heldout_dnll=cmp))
    json.dump(dict(args=vars(a), windows=WINDOWS, results=out), open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
