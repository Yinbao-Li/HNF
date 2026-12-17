#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Eval local HDD inference protocols (no retrain).

  python studies/hdd/tools/eval_local_hdd.py \
    --huygens studies/hdd/outputs/local_huygens/best.pt \
    --gaussian studies/hdd/outputs/local_gaussian/best.pt \
    --propose c2f --paste soft --mix 0.5 \
    --output-dir studies/hdd/results/pilot_local_infer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HDD = Path(__file__).resolve().parents[1]
_REPO = _HDD.parents[1]
sys.path.insert(0, str(_REPO))

from studies.hdd.huygens_degradation import HuygensDegradationDiffusion  # noqa: E402
from studies.hdd.local_window import clamp_centers, crop_windows, energy_peak_centers, paste_windows  # noqa: E402
from studies.hdd.sensor_noise import normalize_btc, snr_db_to_t  # noqa: E402
from hnf.robust_aug import add_real_noise  # noqa: E402
from common.eval_snr_curve import load_sets  # noqa: E402
from common.eval_shift_invariance import run_c2f  # noqa: E402
from common.sweep_seisbench_threshold import metrics_at  # noqa: E402
from common.sweep_stead_c2f_threshold import load_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--huygens", type=Path, required=True)
    p.add_argument("--gaussian", type=Path, required=True)
    p.add_argument("--picker", type=Path, default=_REPO / "outputs/stead_c2f_imp_RSP/last.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-events", type=int, default=1500)
    p.add_argument("--n-noise", type=int, default=500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output-dir", type=Path, default=_HDD / "results" / "pilot_local_infer")
    p.add_argument("--propose", choices=["gt", "energy", "c2f"], default="c2f")
    p.add_argument("--paste", choices=["replace", "soft"], default="soft")
    p.add_argument("--mix", type=float, default=0.5, help="soft paste: weight on denoised patch")
    p.add_argument("--blend", type=int, default=48)
    p.add_argument(
        "--grid",
        action="store_true",
        help="Sweep propose×paste protocols with existing ckpts",
    )
    return p.parse_args()


def build_from_ckpt(path: Path, device: torch.device) -> HuygensDegradationDiffusion:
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
        forward_style=str(a.get("forward_style", "markov")),
        duration_sec=duration_sec,
        local_window_sec=min(2.0, duration_sec),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def c2f_p_peaks(picker, waves_btc: np.ndarray, device, det_th: float = 0.5) -> np.ndarray:
    """Coarse P sample indices from frozen c2f (argmax of gated P curve)."""
    det, p, _ = run_c2f(picker, waves_btc, device, 64, det_th)
    # p: (N,T) half; if no det, still take argmax
    peaks = p.float().argmax(dim=-1).cpu().numpy().astype(np.int64)
    return peaks


def onset_stats(pred_p: np.ndarray, gt_p: np.ndarray, tol: int = 50) -> dict:
    err = np.abs(pred_p.astype(np.float64) - gt_p.astype(np.float64))
    return {
        "mae_samples": float(err.mean()),
        "mae_sec": float(err.mean() / 100.0),
        "within_0.5s": float((err <= tol).mean()),
        "n": int(len(err)),
    }


@torch.no_grad()
def local_denoise_full(
    model: HuygensDegradationDiffusion,
    waves_btc: np.ndarray,
    centers_np: np.ndarray,
    device: torch.device,
    snr_db: float | None,
    mix: float,
    blend: int,
) -> np.ndarray:
    fine = model.encode.fine_len
    outs = []
    bs = 16
    for a in range(0, len(waves_btc), bs):
        w = waves_btc[a : a + bs]
        x = torch.from_numpy(w).to(device).transpose(1, 2).contiguous()
        x_n = normalize_btc(x)
        centers = torch.from_numpy(centers_np[a : a + bs]).to(device)
        starts = clamp_centers(centers, x_n.size(1), fine)
        patch = normalize_btc(crop_windows(x_n, starts, fine))
        if snr_db is None:
            t = torch.full((patch.size(0),), max(1, model.timesteps // 2), device=device, dtype=torch.long)
        else:
            t = snr_db_to_t(torch.full((patch.size(0),), float(snr_db), device=device), model.timesteps)
        hat = model.denoise_obs(patch, t)
        # paste onto the same normalized full trace the picker will see scale of
        full = paste_windows(x_n, hat, starts, blend=blend, mix=mix)
        outs.append(full.transpose(1, 2).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, 0)


def pick_f1(picker, waves, y, device):
    det, p, s = run_c2f(picker, waves, device, 64, 0.5)
    m = metrics_at(det, p, s, y, "eqt", 0.3, 0.5, 50, device)
    peaks = p.float().argmax(dim=-1).cpu().numpy().astype(np.int64)
    return {k: m[k] for k in ("p_f1", "p_precision", "p_recall", "s_f1", "s_precision", "s_recall")}, peaks


def resolve_centers(propose, waves_ev, p_gt, picker, device) -> np.ndarray:
    if propose == "gt":
        return p_gt.copy()
    if propose == "energy":
        x = torch.from_numpy(waves_ev).to(device).transpose(1, 2).contiguous()
        x = normalize_btc(x)
        c = energy_peak_centers(x, search=torch.from_numpy(p_gt).to(device), radius=300)
        return c.cpu().numpy().astype(np.int64)
    # c2f coarse P on the noisy observation itself
    return c2f_p_peaks(picker, waves_ev, device)


def eval_protocol(models, picker, ev_w, only_w, pool_w, y_ev, y, p_gt, device, propose, mix, blend, snr_tags):
    n_ev = len(ev_w)
    out = {}
    for tag, snr in snr_tags:
        if snr is None:
            w_ev = ev_w.astype(np.float32)
        else:
            w_ev = np.stack(
                [add_real_noise(ev_w[i], int(p_gt[i]), pool_w[i], float(snr)) for i in range(n_ev)]
            ).astype(np.float32)
        waves_raw = np.concatenate([w_ev, only_w.astype(np.float32)], 0)
        centers = resolve_centers(propose, w_ev, p_gt, picker, device)
        raw_m, raw_peaks = pick_f1(picker, waves_raw, y, device)
        row = {
            "raw": raw_m,
            "raw_onset": onset_stats(raw_peaks[:n_ev], p_gt),
            "centers_mae_vs_gt": float(np.abs(centers.astype(np.float64) - p_gt).mean()),
        }
        for name, model in models.items():
            den_ev = local_denoise_full(model, w_ev, centers, device, snr, mix=mix, blend=blend)
            den = np.concatenate([den_ev, only_w.astype(np.float32)], 0)
            m, peaks = pick_f1(picker, den, y, device)
            row[name] = m
            row[f"{name}_delta_p_vs_raw"] = float(m["p_f1"] - raw_m["p_f1"])
            row[f"{name}_onset"] = onset_stats(peaks[:n_ev], p_gt)
            row[f"{name}_onset_mae_delta"] = float(
                row[f"{name}_onset"]["mae_samples"] - row["raw_onset"]["mae_samples"]
            )
        out[tag] = row
        print(
            f"  [{propose}/mix={mix:.2f}] {tag}: raw P={raw_m['p_f1']:.4f} "
            f"H ΔP={row['huygens_delta_p_vs_raw']:+.4f} (onsetΔMAE={row['huygens_onset_mae_delta']:+.1f}) "
            f"G ΔP={row['gaussian_delta_p_vs_raw']:+.4f} (onsetΔMAE={row['gaussian_onset_mae_delta']:+.1f})",
            flush=True,
        )
    return out


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    models = {
        "huygens": build_from_ckpt(args.huygens, device),
        "gaussian": build_from_ckpt(args.gaussian, device),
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
    p_gt = y_ev["p_idx"].numpy().astype(np.int64)
    snr_tags = [("clean", None), ("0", 0.0), ("-5", -5.0)]

    if args.grid:
        protocols = [
            ("energy", 1.0, 32),   # old baseline
            ("c2f", 1.0, 48),
            ("c2f", 0.5, 48),
            ("c2f", 0.35, 48),
            ("gt", 0.5, 48),       # oracle center upper bound
        ]
    else:
        mix = 1.0 if args.paste == "replace" else float(args.mix)
        protocols = [(args.propose, mix, int(args.blend))]

    report = {"protocols": {}}
    best = None
    for propose, mix, blend in protocols:
        key = f"propose={propose}|mix={mix:.2f}|blend={blend}"
        print(f"[eval-local] {key}", flush=True)
        block = eval_protocol(
            models, picker, ev_w, only_w, pool_w, y_ev, y, p_gt, device, propose, mix, blend, snr_tags
        )
        report["protocols"][key] = block
        h = block["-5"]["huygens_delta_p_vs_raw"]
        g = block["-5"]["gaussian_delta_p_vs_raw"]
        h_on = block["-5"]["huygens_onset_mae_delta"]
        score = h  # primary: less negative / more positive ΔP
        cand = {"key": key, "delta_p_h": h, "delta_p_g": g, "onset_mae_delta_h": h_on, "score": score}
        if best is None or cand["score"] > best["score"]:
            best = cand

    report["verdict"] = {
        "best_protocol": best,
        "note": (
            "Inference-only sweep on frozen local HDD ckpts. "
            "Centers from c2f/energy/gt; soft paste keeps (1-mix)*raw + mix*denoise in the P window."
        ),
    }
    (args.output_dir / "compare.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# HDD local inference protocol sweep",
        "",
        f"- Best by −5 dB ΔP: **{best['key']}**",
        f"- Huygens ΔP={best['delta_p_h']:+.4f}, Gaussian ΔP={best['delta_p_g']:+.4f}",
        f"- Huygens onset ΔMAE={best['onset_mae_delta_h']:+.1f} samples",
        "",
        report["verdict"]["note"],
        "",
    ]
    for key, block in report["protocols"].items():
        h = block["-5"]["huygens_delta_p_vs_raw"]
        g = block["-5"]["gaussian_delta_p_vs_raw"]
        lines.append(f"- `{key}` −5 dB: H {h:+.4f} / G {g:+.4f}")
    (args.output_dir / "CONCLUSION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report["verdict"], indent=2), flush=True)
    print(f"[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
