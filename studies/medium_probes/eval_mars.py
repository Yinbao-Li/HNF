#!/usr/bin/env python3
"""Zero-shot phase picking on InSight marsquakes (MQS V14 manual picks) for STEAD-trained pickers.

Protocol
- One 60 s model window per onset pick (P/Pg → P task, S/Sg → S task); S−P on Mars is 2–8 min, so
  each window holds one labelled phase, placed uniformly in [pick_min, pick_max] s (seeded).
- Noise windows: one per event, ending `noise_gap` s before the earlier of MQS 'start' and the first
  onset, rejected if it overlaps any catalogued event (all MQS types, incl. SF) ± 60 s.
- ZNE 20 sps → demean, zero-phase bandpass, linear resample to 6000 samples (ENZ). With
  --time-scale k the window spans 60·k s of Mars time (signals appear k× faster to the model);
  tolerances are always in Mars seconds.
- Decode: pick = argmax of the phase probability if the window is detected (c2f / EQT det ≥ 0.5)
  and max ≥ threshold. Hit if |err| ≤ tol. Wrong picks count as FP and FN; noise-window picks as FP.
- 95% CIs: bootstrap over events.

  python studies/medium_probes/eval_mars.py --c2f imp=outputs/stead_c2f_imp_RSP/last.pt \
      --sbc eqt_aug=outputs/sb_aug_eqt/last.pt,pn_aug=outputs/sb_aug_phasenet/last.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime, read
from scipy.signal import butter, sosfiltfilt

_REPO = Path(__file__).resolve().parents[1]
for sub in ("", "common"):
    if str(_REPO / sub) not in sys.path:
        sys.path.insert(0, str(_REPO / sub))

from common.sb_baselines_stead import load_sb  # noqa: E402
from common.eval_shift_invariance import load_sbc, run_c2f, run_sb, run_sbc  # noqa: E402
from common.sweep_seisbench_threshold import MODEL_MAP  # noqa: E402
from common.sweep_stead_c2f_threshold import load_model  # noqa: E402

T = 6000
FS = 20.0
P_PH, S_PH = {"P", "Pg"}, {"S", "Sg"}
LF_FAMILY = {"LOW_FREQUENCY", "BROADBAND"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--picks", type=Path, default=Path("data/mars/mqs_v14_picks.csv"))
    p.add_argument("--wave-dir", type=Path, default=Path("data/mars/wave"))
    p.add_argument("--c2f", default="imp=outputs/stead_c2f_imp_RSP/last.pt")
    p.add_argument("--sbc", default="eqt_aug=outputs/sb_aug_eqt/last.pt,pn_aug=outputs/sb_aug_phasenet/last.pt")
    p.add_argument("--seisbench", default="eqt,phasenet")
    p.add_argument("--qualities", default="A,B,C")
    p.add_argument("--band", default="0.1,9", help="'fmin,fmax' Hz in Mars time; fmax is capped at 45/k")
    p.add_argument("--family-band", action="store_true",
                   help="LF/BB: 0.1–1 Hz, HF/2.4 Hz/VF: 1–9 Hz (MQS-style; uses the catalogue event type)")
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument("--pick-min", type=float, default=10.0, help="model seconds")
    p.add_argument("--pick-max", type=float, default=45.0)
    p.add_argument("--noise-gap", type=float, default=30.0)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--tolerances", default="1,2,5,10")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("outputs/mars/zs_k1.json"))
    return p.parse_args()


def event_table(picks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev, x in picks.groupby("event"):
        t = {ph: [UTCDateTime(v) for v in x[x.phase == ph].time] for ph in set(x.phase)}
        rows.append({"event": ev, "type": x.type.iloc[0], "quality": x.quality.iloc[0],
                     "start": min(t["start"]) if "start" in t else None,
                     "end": max(t["end"]) if "end" in t else None})
    return pd.DataFrame(rows)


def band_for(args, etype: str, k: float) -> tuple[float, float]:
    lo, hi = ((0.1, 1.0) if etype in LF_FAMILY else (1.0, 9.0)) if args.family_band else \
        tuple(float(v) for v in args.band.split(","))
    return lo, min(hi, 45.0 / k, 9.5)


def cut(st, t0: UTCDateTime, span: float, band: tuple[float, float]) -> np.ndarray | None:
    """(3, T) ENZ window of `span` Mars seconds starting at t0, or None if data are missing."""
    n_native = int(round(span * FS))
    out = []
    for comp in "ENZ":
        tr = st.select(component=comp)
        if not tr:
            return None
        tr = tr[0]
        i0 = int(round((t0 - tr.stats.starttime) * FS))
        pad = int(30 * FS)
        if i0 - pad < 0 or i0 + n_native + pad > tr.stats.npts:
            return None
        seg = tr.data[i0 - pad:i0 + n_native + pad].astype(np.float64)
        if np.count_nonzero(seg) < 0.9 * seg.size:
            return None
        seg = seg - seg.mean()
        sos = butter(4, list(band), btype="bandpass", fs=FS, output="sos")
        seg = sosfiltfilt(sos, seg)[pad:pad + n_native]
        out.append(np.interp(np.linspace(0, n_native - 1, T), np.arange(n_native), seg))
    return np.stack(out).astype(np.float32)


def build_windows(args, picks: pd.DataFrame, events: pd.DataFrame, rng):
    k = args.time_scale
    span = 60.0 * k
    qual = set(args.qualities.split(","))
    busy = [(r.event, r.start - 60, r.end + 60) for r in events.itertuples()
            if r.start is not None and r.end is not None]
    onset = picks[picks.phase.isin(P_PH | S_PH) & picks.quality.isin(qual) & (picks.preferred == 1)].copy()
    win, meta = [], []
    for ev, x in onset.groupby("event"):
        path = args.wave_dir / f"{ev}.mseed"
        if not path.exists():
            continue
        st = read(str(path))
        etype = x.type.iloc[0]
        band = band_for(args, etype, k)
        for r in x.itertuples():
            t_pick = UTCDateTime(r.time)
            off = rng.uniform(args.pick_min, args.pick_max) * k
            w = cut(st, t_pick - off, span, band)
            if w is None:
                continue
            unc = np.nanmax([r.unc_lo, r.unc_hi]) if np.isfinite([r.unc_lo, r.unc_hi]).any() else np.nan
            win.append(w)
            meta.append({"event": ev, "type": etype, "quality": r.quality,
                         "task": "P" if r.phase in P_PH else "S", "phase": r.phase,
                         "label_idx": off / span * T, "unc": float(unc), "noise": False})
        ev_row = events[events.event == ev].iloc[0]
        first = min(UTCDateTime(t) for t in x.time)
        anchor = min(first, ev_row.start) if ev_row.start is not None else first
        t1 = anchor - args.noise_gap
        t0 = t1 - span
        if any(e != ev and not (t1 < a or t0 > b) for e, a, b in busy):
            continue
        w = cut(st, t0, span, band)
        if w is not None:
            win.append(w)
            meta.append({"event": ev, "type": etype, "quality": ev_row.quality, "task": "noise",
                         "phase": "", "label_idx": -1.0, "unc": np.nan, "noise": True})
    return np.stack(win), pd.DataFrame(meta)


def infer(models, waves, device, bs, det_th):
    out = {}
    for name, (kind, model) in models.items():
        if kind == "c2f":
            det, p, s = run_c2f(model, waves, device, bs, -1.0)
        elif kind.startswith("sbc:"):
            det, p, s = run_sbc(model, kind[4:], waves, device, bs)
        else:
            det, p, s = run_sb(model, kind, waves, device, bs)
        out[name] = {"det": None if det is None else det.float().numpy(),
                     "p": p.float().numpy(), "s": s.float().numpy()}
    return out


def score(pred, meta: pd.DataFrame, task: str, th: float, det_th: float, use_gate: bool, k: float):
    """Per-window outcome for one task: err in Mars seconds (nan = no pick), picked flag."""
    rows = meta.index[(meta.task == task) | meta.noise].to_numpy()
    prob = pred["p" if task == "P" else "s"][rows]
    det = pred["det"]
    gate = np.ones(len(rows), bool) if (det is None or not use_gate) else det[rows] >= det_th
    mx = prob.max(-1)
    picked = gate & (mx >= th)
    idx = prob.argmax(-1)
    lab = meta.label_idx.to_numpy()[rows]
    sec_per_bin = 60.0 * k / T
    err = np.where(picked & ~meta.noise.to_numpy()[rows], np.abs(idx - lab) * sec_per_bin, np.nan)
    return rows, picked, err


def f1_counts(picked, err, noise, unc, tol):
    ev = ~noise
    hit = ev & picked & (err <= (tol if tol != "unc" else np.maximum(np.nan_to_num(unc, nan=1.0), 1.0)))
    tp = hit.sum()
    fp = (noise & picked).sum() + (ev & picked & ~hit).sum()
    fn = (ev & ~hit).sum()
    return tp, fp, fn


def summarize(picked, err, meta_rows: pd.DataFrame, tols, n_boot, rng):
    noise = meta_rows.noise.to_numpy()
    unc = meta_rows.unc.to_numpy()
    events = meta_rows.event.to_numpy()
    uniq = np.unique(events)
    groups = {e: np.flatnonzero(events == e) for e in uniq}
    res = {"n_event_windows": int((~noise).sum()), "n_noise_windows": int(noise.sum()),
           "fp_rate_noise": float(picked[noise].mean()) if noise.any() else None,
           "pick_rate_event": float(picked[~noise].mean()) if (~noise).any() else None}
    ev_err = err[~noise & picked]
    res["median_abs_err_s"] = float(np.median(ev_err)) if ev_err.size else None
    boots = [np.concatenate([groups[e] for e in rng.choice(uniq, len(uniq))]) for _ in range(n_boot)]
    for tol in tols:
        tp, fp, fn = f1_counts(picked, err, noise, unc, tol)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        rec = tp / max((~noise).sum(), 1)
        bf1, brec = [], []
        for b in boots:
            t2, f2, n2 = f1_counts(picked[b], err[b], noise[b], unc[b], tol)
            bf1.append(2 * t2 / max(2 * t2 + f2 + n2, 1))
            brec.append(t2 / max((~noise[b]).sum(), 1))
        res[f"tol_{tol}"] = {"f1": float(f1), "f1_ci": [float(np.percentile(bf1, 2.5)), float(np.percentile(bf1, 97.5))],
                             "recall": float(rec),
                             "recall_ci": [float(np.percentile(brec, 2.5)), float(np.percentile(brec, 97.5))]}
    return res


def main():
    args = parse_args()
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    picks = pd.read_csv(args.picks)
    events = event_table(picks)
    waves, meta = build_windows(args, picks, events, rng)
    meta["family"] = np.where(meta.type.isin(LF_FAMILY), "LF", "HF")
    print(f"[mars] k={args.time_scale:g} band={'family' if args.family_band else args.band} windows={len(waves)} "
          f"(P {int((meta.task == 'P').sum())}, S {int((meta.task == 'S').sum())}, noise {int(meta.noise.sum())})",
          flush=True)

    models = {}
    for spec in [s for s in args.c2f.split(",") if s]:
        name, path = spec.split("=")
        models[name] = ("c2f", load_model(Path(path), device)[0])
    for spec in [s for s in args.sbc.split(",") if s]:
        name, path = spec.split("=")
        kind, m = load_sbc(Path(path), device)
        models[name] = ("sbc:" + kind, m)
    for key in [s for s in args.seisbench.split(",") if s]:
        label, cls, weights, kind = MODEL_MAP[key]
        models[label] = (kind, load_sb(cls, weights).to(device).eval())

    with torch.no_grad():
        preds = infer(models, waves, device, args.batch_size, args.det_threshold)

    tols = [float(t) for t in args.tolerances.split(",")] + ["unc"]
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "n_windows": len(waves), "results": {}}
    for name, pred in preds.items():
        report["results"][name] = {}
        for gate_name, use_gate, th in (("gated_th0.3", True, args.pick_threshold), ("nogate_th0.1", False, 0.1)):
            row = {}
            for task in ("P", "S"):
                rows, picked, err = score(pred, meta, task, th, args.det_threshold, use_gate, args.time_scale)
                mrows = meta.loc[rows].reset_index(drop=True)
                row[task] = {"all": summarize(picked, err, mrows, tols, args.n_boot, rng)}
                for fam in ("LF", "HF"):
                    sel = (mrows.family == fam).to_numpy()
                    if (sel & ~mrows.noise.to_numpy()).sum() >= 10:
                        row[task][fam] = summarize(picked[sel], err[sel], mrows[sel].reset_index(drop=True),
                                                   tols, args.n_boot, rng)
            report["results"][name][gate_name] = row
            a = row["P"]["all"], row["S"]["all"]
            print(f"  {name:14s} {gate_name:12s} " + " | ".join(
                f"{t} F1 tol5={x['tol_5.0']['f1']:.3f} unc={x['tol_unc']['f1']:.3f} rec5={x['tol_5.0']['recall']:.3f} "
                f"FP={x['fp_rate_noise']:.3f} medErr={x['median_abs_err_s'] if x['median_abs_err_s'] is None else round(x['median_abs_err_s'], 1)}"
                for t, x in zip("PS", a)), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.output.with_suffix(".npz"), meta=meta.to_records(index=False),
                        **{f"{n}_{c}": v[c].astype(np.float16) for n, v in preds.items() for c in ("p", "s")
                           if v[c] is not None})
    print(f"[done] → {args.output}", flush=True)


if __name__ == "__main__":
    main()
