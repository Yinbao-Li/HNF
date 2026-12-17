"""Medium-probe feasibility: can STEAD-length coda separate scattering (g0) from intrinsic absorption (b)?

Forward model (Huygens secondary sources = scatterers; incoherent energy transport):
3D isotropic radiative transfer, Paasschens (1997) approximation, as used by Qopen
(Sens-Schoenfelder & Wegler 2006; Eulenfeld & Wegler 2016):

  E(r,t) = W * e^{-b t} * [ e^{-g0 v t} delta(t - r/v) / (4 pi r^2 v)
                            + H(vt - r) (1 - r^2/v^2t^2)^{1/8} (3 g0 / (4 pi v t))^{3/2} e^{-g0 v t}
                              * F(g0 v t (1 - r^2/v^2t^2)^{3/4}) ],   F(x) = e^x sqrt(1 + 2.026/x)

g0 = scattering coefficient (1/km; transport mean free path 1/g0), b = intrinsic decay (1/s, = 2 pi f / Q_i),
W = unknown source energy x site amplification (cancels in window ratios).

Per trace: window energies after S onset; log-ratios to the last window (W cancels).
Nuisances: radiation pattern on the direct (ballistic) part only (lognormal sigma_rad),
per-window measurement scatter (lognormal sigma_meas).
Per path-cell: fit (g0, b) jointly over N traces spanning 20-120 km (MLTWA-style).

Reports, over random repeats: relative error of g0 and b, their estimate correlation (trade-off),
and the detectability of a factor-1.5 contrast in g0 vs in b between two cells.
"""
import argparse, json, os
import numpy as np
from scipy.optimize import least_squares

V = 3.5  # S velocity km/s


def F(x):
    return np.exp(x) * np.sqrt(1 + 2.026 / np.maximum(x, 1e-9))


def window_energies(r, g0, b, windows, dt=0.05):
    """r: (N,) distances. Returns ballistic energy (N,) and scattered energy per window (N, n_windows), W=1."""
    r = np.atleast_1d(r)
    tS = r / V
    ball = np.exp(-(g0 * V + b) * tS) / (4 * np.pi * r ** 2 * V)  # all ballistic energy falls in window 0
    out = []
    for t0, t1 in windows:
        t = tS[:, None] + np.arange(t0 + dt / 2, t1, dt)[None, :]  # midpoint rule
        q = np.clip(1 - (r[:, None] / (V * t)) ** 2, 1e-12, 1)
        x = g0 * V * t * q ** 0.75
        e = q ** 0.125 * (3 * g0 / (4 * np.pi * V * t)) ** 1.5 * np.exp(x - g0 * V * t) * np.sqrt(1 + 2.026 / np.maximum(x, 1e-9))
        out.append(np.sum(e * np.exp(-b * t), axis=1) * dt)
    return ball, np.stack(out, axis=1)


def obs_logratios(r, g0, b, windows, rng, s_rad, s_meas):
    ball, E = window_energies(r, g0, b, windows)
    E[:, 0] += ball * np.exp(rng.normal(0, s_rad, ball.size))  # radiation pattern hits the direct wave
    E = E * np.exp(rng.normal(0, s_meas, E.shape))
    return np.log(E[:, :-1] / E[:, -1:])


def model_logratios(r, g0, b, windows):
    ball, E = window_energies(r, g0, b, windows)
    E[:, 0] += ball
    return np.log(E[:, :-1] / E[:, -1:])


def fit_cell(rs, Y, windows):
    def res(p):
        g0, b = np.exp(p)
        return (model_logratios(rs, g0, b, windows) - Y).ravel()
    best = None
    for g_init in [0.003, 0.03]:
        for b_init in [0.01, 0.04]:
            s = least_squares(res, np.log([g_init, b_init]), bounds=(np.log([1e-4, 1e-4]), np.log([0.2, 0.5])))
            if best is None or s.cost < best.cost:
                best = s
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * (2 * best.cost / max(1, len(best.fun) - 2))
        corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    except np.linalg.LinAlgError:
        corr = np.nan
    return np.exp(best.x), corr


WINDOW_SETS = {
    "short (STEAD typical, 10 s after S)": [(0, 2.5), (2.5, 5), (5, 7.5), (7.5, 10)],
    "medium (20 s after S)": [(0, 3), (3, 8), (8, 14), (14, 20)],
    "long (classic MLTWA, 40 s)": [(0, 5), (5, 15), (15, 25), (25, 40)],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--s-rad", type=float, default=0.6)
    ap.add_argument("--s-meas", type=float, default=0.25)
    ap.add_argument("--out", default="results/medium_probe/identifiability.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    truths = [(0.003, 0.02), (0.01, 0.02), (0.01, 0.05), (0.03, 0.05)]
    rows = []
    print(f"{'windows':38s} {'N':>4s} {'g0 true':>7s} {'b true':>6s} {'g0 relerr':>9s} {'b relerr':>8s} {'corr(g,b)':>9s}")
    for wname, windows in WINDOW_SETS.items():
        for N in [50, 200]:
            for g0, b in truths:
                eg, eb, cs = [], [], []
                for _ in range(a.repeats):
                    rs = rng.uniform(20, 120, N)
                    Y = obs_logratios(rs, g0, b, windows, rng, a.s_rad, a.s_meas)
                    (gh, bh), c = fit_cell(rs, Y, windows)
                    eg.append(abs(np.log(gh / g0))); eb.append(abs(np.log(bh / b))); cs.append(c)
                row = dict(windows=wname, N=N, g0=g0, b=b, g0_med_abs_logerr=float(np.median(eg)),
                           b_med_abs_logerr=float(np.median(eb)), corr_med=float(np.nanmedian(cs)))
                rows.append(row)
                print(f"{wname:38s} {N:4d} {g0:7.3f} {b:6.3f} {np.expm1(np.median(eg)):9.2f} {np.expm1(np.median(eb)):8.2f} {np.nanmedian(cs):9.2f}", flush=True)

    # contrast detectability: two cells differing by x1.5 in g0 only, or in b only (N=200 per cell)
    print("\nContrast test (N=200/cell, base g0=0.01, b=0.03): fraction of repeats where the fitted ratio has the right sign and the other parameter's ratio stays within x1.2")
    contrast = []
    for wname, windows in WINDOW_SETS.items():
        for which in ["g0", "b"]:
            ok = 0
            for _ in range(a.repeats):
                params = []
                for mult in [1.0, 1.5]:
                    g0, b = 0.01, 0.03
                    if which == "g0": g0 *= mult
                    else: b *= mult
                    rs = rng.uniform(20, 120, 200)
                    Y = obs_logratios(rs, g0, b, windows, rng, a.s_rad, a.s_meas)
                    params.append(fit_cell(rs, Y, windows)[0])
                rg, rb = params[1][0] / params[0][0], params[1][1] / params[0][1]
                hit, other = (rg, rb) if which == "g0" else (rb, rg)
                ok += (hit > 1.15) and (1 / 1.2 < other < 1.2)
            contrast.append(dict(windows=wname, varied=which, success=ok / a.repeats))
            print(f"  {wname:38s} vary {which:3s}: correctly attributed in {ok}/{a.repeats}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows, contrast=contrast), open(a.out, "w"), indent=1)
    print("saved", a.out)
