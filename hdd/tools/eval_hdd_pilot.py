#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate HDD: event+STEAD-noise denoise vs frozen c2f picks.

  python hdd/tools/eval_hdd_pilot.py \
    --huygens hdd/outputs/huygens_pilot/best.pt \
    --gaussian hdd/outputs/gaussian_pilot/best.pt \
    --output-dir hdd/results/pilot_v3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

_HDD = Path(__file__).resolve().parents[1]
_REPO = _HDD.parent
sys.path.insert(0, str(_REPO))

from hdd.huygens_degradation import HuygensDegradationDiffusion  # noqa: E402
from hdd.sensor_noise import mix_real_noise, normalize_btc, snr_db_to_t  # noqa: E402
from hnf.robust_aug import add_real_noise  # noqa: E402
from hnf.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from tools.eval_snr_curve import load_sets  # noqa: E402
from tools.eval_shift_invariance import run_c2f  # noqa: E402
from tools.sweep_seisbench_threshold import metrics_at  # noqa: E402
from tools.sweep_stead_c2f_threshold import load_model  # noqa: E402
from tools.train_stead_picking import move_batch_to_device  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--huygens", type=Path, required=True)
    p.add_argument("--gaussian", type=Path, required=True)
    p.add_argument("--picker", type=Path, default=_REPO / "outputs/stead_c2f_imp_RSP/last.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-recon", type=int, default=1000)
    p.add_argument("--n-snr-events", type=int, default=1500)
    p.add_argument("--n-snr-noise", type=int, default=500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--snr-db-min", type=float, default=-5.0)
    p.add_argument("--snr-db-max", type=float, default=15.0)
    p.add_argument("--output-dir", type=Path, default=_HDD / "results" / "pilot_v3")
    return p.parse_args()


def build_from_ckpt(path: Path, device: torch.device) -> HuygensDegradationDiffusion:
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    if not isinstance(a, dict):
        a = vars(a) if hasattr(a, "__dict__") else {}
    mode = str(a.get("mode", "huygens"))
    model = HuygensDegradationDiffusion(
        timesteps=int(a.get("timesteps", 4)),
        dim=int(a.get("dim", 96)),
        mode=mode,
        freeze_huygens=bool(a.get("freeze_huygens", True)),
        n_huygens_blocks=int(a.get("n_huygens_blocks", 1)),
        h_mix_alpha=float(a.get("h_mix_alpha", 0.25 if mode == "huygens" else 0.0)),
        physics_prob=float(a.get("physics_prob", 0.5 if mode == "huygens" else 0.0)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def denoise_mse_table(model, ev_loader, nz_loader, device, snr_lo, snr_hi):
    """Train-aligned: y=s+noise → predict s (with physical degrade on obs)."""
    mses = []
    nz_iter = iter(nz_loader)
    for batch_ev in ev_loader:
        try:
            batch_nz = next(nz_iter)
        except StopIteration:
            nz_iter = iter(nz_loader)
            batch_nz = next(nz_iter)
        batch_ev = move_batch_to_device(batch_ev, device)
        batch_nz = move_batch_to_device(batch_nz, device)
        s = normalize_btc(batch_ev["x"])
        n = normalize_btc(batch_nz["x"])
        b = s.size(0)
        snr = torch.empty(b, device=device).uniform_(snr_lo, snr_hi)
        p_idx = batch_ev.get("p_idx")
        y = normalize_btc(mix_real_noise(s, n, snr, None if p_idx is None else p_idx.to(device)))
        t = snr_db_to_t(snr, model.timesteps, snr_lo, snr_hi)
        out = model(s, t_steps=t, x_obs=y, apply_huygens=False)
        mses.append(torch.mean((out["x_hat"] - s) ** 2, dim=(1, 2)).cpu())
    mses = torch.cat(mses).numpy()
    return {"mse_mean": float(mses.mean()), "mse_std": float(mses.std()), "n": int(len(mses))}


@torch.no_grad()
def denoise_batch(model, waves_btc: np.ndarray, device, snr_db: float | None) -> np.ndarray:
    """Inference denoise_obs on (N,3,T) numpy."""
    outs = []
    bs = 16
    for a in range(0, len(waves_btc), bs):
        x = torch.from_numpy(waves_btc[a : a + bs]).to(device).transpose(1, 2).contiguous()
        x = normalize_btc(x)
        if snr_db is None:
            t = torch.full((x.size(0),), max(1, model.timesteps // 2), device=device, dtype=torch.long)
        else:
            snr = torch.full((x.size(0),), float(snr_db), device=device)
            t = snr_db_to_t(snr, model.timesteps, -5.0, 15.0)
        y = model.denoise_obs(x, t)
        outs.append(y.transpose(1, 2).cpu().numpy().astype(np.float32))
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
        "huygens": build_from_ckpt(args.huygens, device),
        "gaussian": build_from_ckpt(args.gaussian, device),
    }
    picker, _, _ = load_model(args.picker, device)

    val_ev = STEADPickingDataset(
        "val",
        seq_len=6000,
        max_event_traces=args.n_recon,
        max_noise_traces=0,
        seed=args.seed,
        augment=False,
        load_geometry=False,
    )
    val_nz = STEADPickingDataset(
        "val",
        seq_len=6000,
        max_event_traces=0,
        max_noise_traces=max(args.n_recon, 64),
        seed=args.seed + 1,
        augment=False,
        load_geometry=False,
    )
    ev_loader = DataLoader(val_ev, batch_size=args.batch_size, shuffle=False, num_workers=2)
    nz_loader = DataLoader(
        val_nz,
        batch_size=args.batch_size,
        sampler=RandomSampler(val_nz, replacement=True, num_samples=max(len(val_ev), args.batch_size)),
        num_workers=2,
    )

    report = {"objective": "recover_event_from_stead_noise_mix_v3", "denoise_mse": {}, "pick_snr_denoise": {}}
    print("[eval] denoise MSE (event+STEAD noise → event)…", flush=True)
    for name, model in models.items():
        report["denoise_mse"][name] = denoise_mse_table(
            model, ev_loader, nz_loader, device, args.snr_db_min, args.snr_db_max
        )
        print(
            f"  {name}: mse={report['denoise_mse'][name]['mse_mean']:.4f}",
            flush=True,
        )

    print("[eval] SNR denoise → pick (aligned denoise_obs)…", flush=True)
    ev_w, pool_w, only_w, y_ev = load_sets(args.n_snr_events, args.n_snr_noise, args.seed, "test")
    n_ev, n_nz = len(ev_w), len(only_w)
    y = {
        "p_idx": torch.cat([y_ev["p_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "s_idx": torch.cat([y_ev["s_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "p_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "s_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "is_event": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
    }

    for snr in ["clean", "0", "-5"]:
        if snr == "clean":
            w_ev = ev_w.astype(np.float32)
            snr_val = None
        else:
            w_ev = np.stack(
                [add_real_noise(ev_w[i], int(y_ev["p_idx"][i]), pool_w[i], float(snr)) for i in range(n_ev)]
            ).astype(np.float32)
            snr_val = float(snr)
        waves = np.concatenate([w_ev, only_w.astype(np.float32)], 0)
        row = {"raw": pick_f1(picker, waves, y, device)}
        for name, model in models.items():
            den = denoise_batch(model, waves, device, snr_val)
            row[name] = pick_f1(picker, den, y, device)
            row[f"{name}_delta_p_vs_raw"] = float(row[name]["p_f1"] - row["raw"]["p_f1"])
        report["pick_snr_denoise"][snr] = row
        print(
            f"  snr={snr}: raw P={row['raw']['p_f1']:.4f} "
            f"huygens={row['huygens']['p_f1']:.4f} (Δ{row['huygens_delta_p_vs_raw']:+.4f}) "
            f"gauss={row['gaussian']['p_f1']:.4f} (Δ{row['gaussian_delta_p_vs_raw']:+.4f})",
            flush=True,
        )

    h_mse = report["denoise_mse"]["huygens"]["mse_mean"]
    g_mse = report["denoise_mse"]["gaussian"]["mse_mean"]
    h_d5 = report["pick_snr_denoise"]["-5"]["huygens_delta_p_vs_raw"]
    g_d5 = report["pick_snr_denoise"]["-5"]["gaussian_delta_p_vs_raw"]
    report["verdict"] = {
        "denoise_mse_winner": "huygens" if h_mse < g_mse - 1e-4 else ("gaussian" if g_mse < h_mse - 1e-4 else "tie"),
        "mse_huygens": h_mse,
        "mse_gaussian": g_mse,
        "snr_m5_delta_huygens": h_d5,
        "snr_m5_delta_gaussian": g_d5,
        "note": (
            "GT = STEAD event; obs = event + STEAD noise. "
            "Pick metric uses denoise_obs (encode obs → reverse), aligned with sensor-noise training."
        ),
    }

    (args.output_dir / "compare.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# HDD pilot v3 — weak frozen residual-H denoise",
        "",
        "GT = event; obs = event + STEAD noise; train optional residual-H (α) from c2f; infer = denoise_obs.",
        "",
        f"- Denoise MSE: huygens **{h_mse:.4f}** vs gaussian **{g_mse:.4f}** → **{report['verdict']['denoise_mse_winner']}**",
        f"- Real-noise −5 dB denoise ΔP vs raw: huygens **{h_d5:+.4f}**, gaussian **{g_d5:+.4f}**",
        "",
        report["verdict"]["note"],
        "",
        "New paper track (HDD); not TGRS.",
    ]
    (args.output_dir / "CONCLUSION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report["verdict"], indent=2), flush=True)
    print(f"[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
