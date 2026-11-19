#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Eval local HDD: denoise P-window, paste back, frozen c2f pick.

  python hdd/tools/eval_local_hdd.py \
    --huygens hdd/outputs/local_huygens/best.pt \
    --gaussian hdd/outputs/local_gaussian/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HDD = Path(__file__).resolve().parents[1]
_REPO = _HDD.parent
sys.path.insert(0, str(_REPO))

from hdd.huygens_degradation import HuygensDegradationDiffusion  # noqa: E402
from hdd.local_window import (  # noqa: E402
    clamp_centers,
    crop_windows,
    energy_peak_centers,
    paste_windows,
)
from hdd.sensor_noise import normalize_btc, snr_db_to_t  # noqa: E402
from hnf.robust_aug import add_real_noise  # noqa: E402
from tools.eval_snr_curve import load_sets  # noqa: E402
from tools.eval_shift_invariance import run_c2f  # noqa: E402
from tools.sweep_seisbench_threshold import metrics_at  # noqa: E402
from tools.sweep_stead_c2f_threshold import load_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--huygens", type=Path, required=True)
    p.add_argument("--gaussian", type=Path, required=True)
    p.add_argument("--picker", type=Path, default=_REPO / "outputs/stead_c2f_imp_RSP/last.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-events", type=int, default=1500)
    p.add_argument("--n-noise", type=int, default=500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output-dir", type=Path, default=_HDD / "results" / "pilot_local")
    p.add_argument("--propose", choices=["gt", "energy"], default="energy",
                   help="Window center: labeled P or energy peak (optionally near P)")
    return p.parse_args()


def build_from_ckpt(path: Path, device: torch.device) -> tuple[HuygensDegradationDiffusion, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    if not isinstance(a, dict):
        a = vars(a) if hasattr(a, "__dict__") else {}
    mode = str(a.get("mode", "huygens"))
    fine_len = int(a.get("fine_len", 400))
    coarse_len = int(a.get("coarse_len", fine_len // 4))
    duration_sec = float(a.get("duration_sec", fine_len / 100.0))
    model = HuygensDegradationDiffusion(
        fine_len=fine_len,
        coarse_len=coarse_len,
        timesteps=int(a.get("timesteps", 4)),
        dim=int(a.get("dim", 96)),
        mode=mode,
        freeze_huygens=bool(a.get("freeze_huygens", True)),
        n_huygens_blocks=1,
        h_mix_alpha=float(a.get("h_mix_alpha", 0.35 if mode == "huygens" else 0.0)),
        physics_prob=float(a.get("physics_prob", 0.7 if mode == "huygens" else 0.0)),
        duration_sec=duration_sec,
        local_window_sec=min(2.0, duration_sec),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, a


@torch.no_grad()
def local_denoise_full(
    model: HuygensDegradationDiffusion,
    waves_btc: np.ndarray,
    p_idx: np.ndarray,
    device: torch.device,
    propose: str,
    snr_db: float | None,
) -> np.ndarray:
    """waves (N,3,T) → denoise local window → paste → (N,3,T)."""
    fine = model.encode.fine_len
    outs = []
    bs = 16
    for a in range(0, len(waves_btc), bs):
        w = waves_btc[a : a + bs]
        x = torch.from_numpy(w).to(device).transpose(1, 2).contiguous()  # B,T,3
        x = normalize_btc(x)
        p = torch.from_numpy(p_idx[a : a + bs]).to(device)
        if propose == "gt":
            centers = p.clamp(0, x.size(1) - 1)
        else:
            centers = energy_peak_centers(x, search=p, radius=300)
        starts = clamp_centers(centers, x.size(1), fine)
        patch = normalize_btc(crop_windows(x, starts, fine))
        if snr_db is None:
            t = torch.full((patch.size(0),), max(1, model.timesteps // 2), device=device, dtype=torch.long)
        else:
            t = snr_db_to_t(torch.full((patch.size(0),), float(snr_db), device=device), model.timesteps)
        hat = model.denoise_obs(patch, t)
        full = paste_windows(x, hat, starts, blend=32)
        outs.append(full.transpose(1, 2).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, 0)


def pick_f1(picker, waves, y, device):
    det, p, s = run_c2f(picker, waves, device, 64, 0.5)
    m = metrics_at(det, p, s, y, "eqt", 0.3, 0.5, 50, device)
    return {k: m[k] for k in ("p_f1", "p_precision", "p_recall", "s_f1", "s_precision", "s_recall")}


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    models = {
        "huygens": build_from_ckpt(args.huygens, device)[0],
        "gaussian": build_from_ckpt(args.gaussian, device)[0],
    }
    picker, _, _ = load_model(args.picker, device)

    ev_w, pool_w, only_w, y_ev = load_sets(args.n_events, args.n_noise, args.seed, "test")
    n_ev, n_nz = len(ev_w), len(only_w)
    y = {
        "p_idx": torch.cat([y_ev["p_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "s_idx": torch.cat([y_ev["s_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "p_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "s_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "is_event": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
    }
    p_ev = y_ev["p_idx"].numpy().astype(np.int64)

    report = {"propose": args.propose, "pick": {}}
    print(f"[eval-local] propose={args.propose}", flush=True)
    for tag, snr in [("clean", None), ("0", 0.0), ("-5", -5.0)]:
        if snr is None:
            w_ev = ev_w.astype(np.float32)
        else:
            w_ev = np.stack(
                [add_real_noise(ev_w[i], int(p_ev[i]), pool_w[i], float(snr)) for i in range(n_ev)]
            ).astype(np.float32)
        waves = np.concatenate([w_ev, only_w.astype(np.float32)], 0)
        # noise traces: no local denoise (keep raw)
        row = {"raw": pick_f1(picker, waves, y, device)}
        for name, model in models.items():
            den_ev = local_denoise_full(model, w_ev, p_ev, device, args.propose, snr)
            den = np.concatenate([den_ev, only_w.astype(np.float32)], 0)
            row[name] = pick_f1(picker, den, y, device)
            row[f"{name}_delta_p_vs_raw"] = float(row[name]["p_f1"] - row["raw"]["p_f1"])
        report["pick"][tag] = row
        print(
            f"  {tag}: raw P={row['raw']['p_f1']:.4f} "
            f"huygens Δ{row['huygens_delta_p_vs_raw']:+.4f} gauss Δ{row['gaussian_delta_p_vs_raw']:+.4f}",
            flush=True,
        )

    h = report["pick"]["-5"]["huygens_delta_p_vs_raw"]
    g = report["pick"]["-5"]["gaussian_delta_p_vs_raw"]
    report["verdict"] = {
        "pick_winner_m5": "huygens" if h > g + 1e-4 else ("gaussian" if g > h + 1e-4 else "tie"),
        "delta_p_huygens_m5": h,
        "delta_p_gaussian_m5": g,
        "note": "Local P-window physical-degradation diffusion; paste-back then frozen c2f.",
    }
    (args.output_dir / "compare.json").write_text(json.dumps(report, indent=2))
    (args.output_dir / "CONCLUSION.md").write_text(
        "# HDD local P-window pilot\n\n"
        f"- propose={args.propose}\n"
        f"- −5 dB ΔP: huygens **{h:+.4f}**, gaussian **{g:+.4f}** → **{report['verdict']['pick_winner_m5']}**\n"
    )
    print(json.dumps(report["verdict"], indent=2), flush=True)
    print(f"[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
