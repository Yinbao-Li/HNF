#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic multipath recovery: PNF ρ(τ) vs classical envelope / STA-LTA.

Generates P/S Ricker traces with 0–3 secondary arrivals between P and S.
Frozen run28 PNF reads ρ(τ) peaks (using GT P/S for the causal frame so the
board isolates latent readability, not pick errors). Classical baselines count
peaks on wave energy and STA/LTA in the same P–S window.

Example
-------
  PYTHONPATH=. python studies/propagation_dynamics/run_synth_multipath_recovery.py --device cpu --n-trials 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.causal_chain import (
    TAU_HI,
    TAU_LO,
    TAU_N,
    CausalObservables,
    _count_peaks,
    _resample_to_tau,
    _smooth,
    extract_causal_observables,
)
from hnf.synth_waveforms_1d import synthesize_multipath_trace
from common.analyze_stead_picking import load_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/run28/28_ms_fresnel_phys_50ep_local/best.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--seq-len", type=int, default=800)
    p.add_argument("--window-sec", type=float, default=60.0)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--output-dir", default="outputs/synth_multipath_recovery")
    p.add_argument("--bypass-noise-cancel", action="store_true")
    return p.parse_args()


def _stalta(env: np.ndarray, sta: int = 5, lta: int = 40) -> np.ndarray:
    e = np.asarray(env, float)
    c = np.cumsum(np.insert(e, 0, 0.0))
    sta_v = (c[sta:] - c[:-sta]) / sta
    lta_v = (c[lta:] - c[:-lta]) / lta
    out = np.zeros_like(e)
    # align to end of windows
    n = min(sta_v.size, lta_v.size)
    ratio = sta_v[-n:] / np.maximum(lta_v[-n:], 1e-8)
    out[-n:] = ratio
    return out


def count_between_ps(curve: np.ndarray, p_sec: float, s_sec: float, window_sec: float, prominence: float) -> int:
    t = np.linspace(0.0, window_sec, curve.size)
    m = (t > p_sec + 0.3) & (t < s_sec - 0.3)
    seg = curve[m]
    if seg.size < 5:
        return 0
    # normalize segment then count
    seg = seg / max(float(np.max(np.abs(seg))), 1e-12)
    return int(_count_peaks(seg, prominence=prominence))


def rho_peaks_forced(obs: CausalObservables, p_sec: float, s_sec: float) -> dict:
    gap = s_sec - p_sec
    rho_tau = _resample_to_tau(obs.rho, p_sec, gap, obs.window_sec)
    wave_tau = _resample_to_tau(obs.wave_env, p_sec, gap, obs.window_sec)
    rho_shape = rho_tau / max(float(np.abs(rho_tau).max()), 1e-12)
    wave_shape = wave_tau / max(float(np.abs(wave_tau).max()), 1e-12)
    tau = np.linspace(TAU_LO, TAU_HI, TAU_N)
    between = (tau > 0.05) & (tau < 0.95)
    n_rho = float(_count_peaks(rho_shape[between], prominence=0.25))
    n_wave_tau = float(_count_peaks(wave_shape[between], prominence=0.25))
    return {"n_rho_peaks": n_rho, "n_wave_tau_peaks": n_wave_tau, "rho_tau": rho_shape, "wave_tau": wave_shape}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x)
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(len(x), dtype=float)
        return r

    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"[synth-mp] load {args.checkpoint} on {device}", flush=True)
    model, _ = load_model(Path(args.checkpoint), device, bypass_noise_cancel=args.bypass_noise_cancel)
    model.eval()
    if args.bypass_noise_cancel:
        model.bypass_noise_cancel = True

    rng = np.random.default_rng(args.seed)
    rows = []
    t_grid = torch.linspace(0.0, args.window_sec, args.seq_len, device=device).unsqueeze(-1)

    for i in range(args.n_trials):
        n_sec = int(rng.integers(0, 4))  # 0..3
        tp = float(rng.uniform(8.0, 16.0))
        ts = float(tp + rng.uniform(6.0, 16.0))
        noise = float(args.noise_std * rng.uniform(0.5, 1.5))
        x_np, meta = synthesize_multipath_trace(
            tp_sec=tp,
            ts_sec=ts,
            n_secondary=n_sec,
            seq_len=args.seq_len,
            window_sec=args.window_sec,
            noise_std=noise,
            seed=args.seed + i,
            device="cpu",
        )
        x = x_np.unsqueeze(0).to(device)
        with torch.no_grad():
            obs = extract_causal_observables(
                model, x, t_grid, window_sec=args.window_sec, pick_threshold=args.pick_threshold, is_event=True
            )
        # Forced GT frame for latent readout
        forced = rho_peaks_forced(obs, meta["tp_sec"], meta["ts_sec"])
        # Classical in physical time with GT P/S
        env = _smooth(x_np.pow(2).mean(dim=-1).numpy(), max(3, args.seq_len // 100))
        stalta = _stalta(env)
        n_env = count_between_ps(env, meta["tp_sec"], meta["ts_sec"], args.window_sec, prominence=0.35)
        n_stalta = count_between_ps(stalta, meta["tp_sec"], meta["ts_sec"], args.window_sec, prominence=0.35)
        # Model-pick frame (may fail)
        model_n = float("nan")
        if obs.p_sec >= 0 and obs.s_sec > obs.p_sec:
            model_n = rho_peaks_forced(obs, obs.p_sec, obs.s_sec)["n_rho_peaks"]

        rows.append(
            {
                "trial": i,
                "n_secondary_true": meta["n_secondary"],
                "noise_std": meta["noise_std"],
                "tp_sec": meta["tp_sec"],
                "ts_sec": meta["ts_sec"],
                "n_rho_gt_frame": forced["n_rho_peaks"],
                "n_wave_tau_gt_frame": forced["n_wave_tau_peaks"],
                "n_env_phys": n_env,
                "n_stalta_phys": n_stalta,
                "n_rho_model_picks": model_n,
                "det": obs.det,
                "model_p_sec": obs.p_sec,
                "model_s_sec": obs.s_sec,
            }
        )
        if (i + 1) % 40 == 0:
            print(f"[synth-mp] {i+1}/{args.n_trials}", flush=True)

    df_rows = rows
    y = np.array([r["n_secondary_true"] for r in df_rows], float)
    methods = {
        "pnf_rho_gt_frame": np.array([r["n_rho_gt_frame"] for r in df_rows], float),
        "wave_tau_gt_frame": np.array([r["n_wave_tau_gt_frame"] for r in df_rows], float),
        "env_phys": np.array([r["n_env_phys"] for r in df_rows], float),
        "stalta_phys": np.array([r["n_stalta_phys"] for r in df_rows], float),
    }
    summary = {"n_trials": args.n_trials, "noise_std": args.noise_std, "methods": {}, "detection": {}}
    for name, pred in methods.items():
        err = pred - y
        summary["methods"][name] = {
            "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)),
            "pearson": float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-12 else float("nan"),
            "spearman": spearman(pred, y),
            "exact_match_rate": float(np.mean(np.round(pred) == y)),
        }
        # binary: any multipath?
        yt = (y > 0).astype(float)
        yp = (pred > 0).astype(float)
        tp = float(((yp == 1) & (yt == 1)).sum())
        fp = float(((yp == 1) & (yt == 0)).sum())
        fn = float(((yp == 0) & (yt == 1)).sum())
        tn = float(((yp == 0) & (yt == 0)).sum())
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        summary["detection"][name] = {
            "precision": prec,
            "recall": rec,
            "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
            "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
        }
        print(
            f"[synth-mp] {name}: MAE={summary['methods'][name]['mae']:.3f} "
            f"Spearman={summary['methods'][name]['spearman']:.3f} "
            f"detF1={summary['detection'][name]['f1']:.3f}",
            flush=True,
        )

    # stratified by true n
    by_n = {}
    for n in sorted(set(int(v) for v in y)):
        m = y == n
        by_n[str(n)] = {
            name: float(np.mean(np.abs(pred[m] - y[m]))) for name, pred in methods.items()
        }
    summary["mae_by_true_n"] = by_n
    summary["checkpoint"] = args.checkpoint
    summary["bypass_noise_cancel"] = bool(args.bypass_noise_cancel)
    summary["note"] = (
        "ρ peaks use GT P/S causal frame (latent readability). "
        "Classical env/STA-LTA use the same GT P–S window. "
        "Secondary count excludes primary P and S."
    )

    import csv

    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(df_rows[0].keys()))
        w.writeheader()
        w.writerows(df_rows)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Synthetic multipath recovery",
        "",
        f"n_trials={args.n_trials}, noise≈{args.noise_std}, ckpt=`{args.checkpoint}`",
        "",
        "| method | MAE ↓ | Spearman ↑ | exact | det F1 ↑ | balAcc ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in methods:
        m = summary["methods"][name]
        d = summary["detection"][name]
        lines.append(
            f"| `{name}` | {m['mae']:.3f} | {m['spearman']:.3f} | {m['exact_match_rate']:.3f} | "
            f"{d['f1']:.3f} | {d['balanced_accuracy']:.3f} |"
        )
    lines += ["", "## MAE by true secondary count", ""]
    for n, d in by_n.items():
        lines.append(f"- n={n}: " + ", ".join(f"{k}={v:.3f}" for k, v in d.items()))
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[synth-mp] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
