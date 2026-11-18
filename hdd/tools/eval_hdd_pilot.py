#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate HDD pilot: Huygens vs Gaussian matched reverse + frozen c2f picks.

  python hdd/tools/eval_hdd_pilot.py \
    --huygens hdd/outputs/huygens_pilot/best.pt \
    --gaussian hdd/outputs/gaussian_pilot/best.pt \
    --output-dir hdd/results/pilot_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_HDD = Path(__file__).resolve().parents[1]
_REPO = _HDD.parent
sys.path.insert(0, str(_REPO))

from hdd.huygens_degradation import HuygensDegradationDiffusion  # noqa: E402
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
    p.add_argument("--output-dir", type=Path, default=_HDD / "results" / "pilot_v1")
    return p.parse_args()


def build_from_ckpt(path: Path, device: torch.device) -> HuygensDegradationDiffusion:
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    if not isinstance(a, dict):
        a = vars(a) if hasattr(a, "__dict__") else {}
    model = HuygensDegradationDiffusion(
        timesteps=int(a.get("timesteps", 8)),
        dim=int(a.get("dim", 32)),
        mode=str(a.get("mode", "huygens")),
        freeze_huygens=bool(a.get("freeze_huygens", False)),
        n_huygens_blocks=2,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def recon_table(model, loader, device, t_fixed: int | None = None):
    mses, envs = [], []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        x = batch["x"]
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
        b = x.size(0)
        if t_fixed is None:
            t = torch.randint(1, model.timesteps + 1, (b,), device=device)
        else:
            t = torch.full((b,), t_fixed, device=device, dtype=torch.long)
        out = model(x, t)
        mses.append(torch.mean((out["x_hat"] - x) ** 2, dim=(1, 2)).cpu())
        e0 = x.abs().mean(-1)
        eh = out["x_hat"].abs().mean(-1)
        envs.append(torch.mean((eh - e0).abs(), dim=1).cpu())
    mses = torch.cat(mses).numpy()
    envs = torch.cat(envs).numpy()
    return {
        "mse_mean": float(mses.mean()),
        "mse_std": float(mses.std()),
        "env_l1_mean": float(envs.mean()),
        "n": int(len(mses)),
        "t_fixed": t_fixed,
    }


@torch.no_grad()
def recover_batch(model, waves_btc: np.ndarray, device, t_fixed: int) -> np.ndarray:
    """waves (N,3,T) numpy → recovered (N,3,T)."""
    outs = []
    bs = 16
    for a in range(0, len(waves_btc), bs):
        x = torch.from_numpy(waves_btc[a : a + bs]).to(device)  # (B,3,T)
        x = x.transpose(1, 2).contiguous()  # (B,T,3)
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
        t = torch.full((x.size(0),), t_fixed, device=device, dtype=torch.long)
        # Treat input as clean x0 going through forward+reverse (in-domain recovery test),
        # OR for sensor-noise: encode and reverse only at t_fixed without huygens chain.
        # Here: full train-consistent path for fair mode comparison.
        out = model(x, t)
        y = out["x_hat"].transpose(1, 2).cpu().numpy().astype(np.float32)
        outs.append(y)
    return np.concatenate(outs, 0)


@torch.no_grad()
def denoise_heuristic(model, waves_btc: np.ndarray, device, t_fixed: int) -> np.ndarray:
    """Sensor-noise denoise attempt: encode noisy as field, skip H, reverse as if at t_fixed."""
    outs = []
    bs = 16
    for a in range(0, len(waves_btc), bs):
        x = torch.from_numpy(waves_btc[a : a + bs]).to(device).transpose(1, 2).contiguous()
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
        h_r, h_i = model.encode(x)
        # inject noise scale only (no Huygens) to mimic "already degraded"
        u = float(t_fixed) / float(model.timesteps)
        sig = model.degrade.sigma_min + (model.degrade.sigma_max - model.degrade.sigma_min) * u
        h_r = h_r + sig * torch.randn_like(h_r) * 0.25  # light; input already noisy
        h_i = h_i + sig * torch.randn_like(h_i) * 0.25
        t = torch.full((x.size(0),), t_fixed, device=device, dtype=torch.long)
        y = model.reverse(h_r, h_i, t).transpose(1, 2).cpu().numpy().astype(np.float32)
        outs.append(y)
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

    val_ds = STEADPickingDataset(
        "val",
        seq_len=6000,
        max_event_traces=args.n_recon // 2,
        max_noise_traces=args.n_recon // 2,
        seed=args.seed,
        load_geometry=False,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    report = {"recon": {}, "pick_recovery": {}, "pick_snr_heuristic": {}}
    print("[eval] reconstruction (forward+reverse)…", flush=True)
    for name, model in models.items():
        report["recon"][name] = {
            "t_random": recon_table(model, val_loader, device, None),
            "t_max": recon_table(model, val_loader, device, model.timesteps),
            "t_mid": recon_table(model, val_loader, device, max(1, model.timesteps // 2)),
        }
        print(
            f"  {name}: mse@rand={report['recon'][name]['t_random']['mse_mean']:.4f} "
            f"@T={report['recon'][name]['t_max']['mse_mean']:.4f}",
            flush=True,
        )

    # Pick recovery: clean → degrade+reverse → pick vs clean pick
    print("[eval] pick recovery on STEAD test subset…", flush=True)
    ev_w, pool_w, only_w, y_ev = load_sets(args.n_snr_events, args.n_snr_noise, args.seed, "test")
    n_ev, n_nz = len(ev_w), len(only_w)
    y = {
        "p_idx": torch.cat([y_ev["p_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "s_idx": torch.cat([y_ev["s_idx"], torch.zeros(n_nz, dtype=torch.long)]),
        "p_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "s_valid": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
        "is_event": torch.cat([torch.ones(n_ev), torch.zeros(n_nz)]).bool(),
    }
    clean = np.concatenate([ev_w.astype(np.float32), only_w.astype(np.float32)], 0)
    report["pick_recovery"]["clean_baseline"] = pick_f1(picker, clean, y, device)

    for name, model in models.items():
        t_fix = model.timesteps
        recovered = recover_batch(model, clean, device, t_fix)
        # recovered is (N,3,T); run_c2f expects (N,3,T)
        report["pick_recovery"][name] = {
            "after_degrade_reverse_T": pick_f1(picker, recovered, y, device),
            "delta_p_f1_vs_clean": float(
                pick_f1(picker, recovered, y, device)["p_f1"] - report["pick_recovery"]["clean_baseline"]["p_f1"]
            ),
        }
        # avoid double pick_f1 call
        m = report["pick_recovery"][name]["after_degrade_reverse_T"]
        report["pick_recovery"][name]["delta_p_f1_vs_clean"] = float(
            m["p_f1"] - report["pick_recovery"]["clean_baseline"]["p_f1"]
        )
        print(
            f"  {name} recover@T P F1={m['p_f1']:.4f} "
            f"(Δ vs clean {report['pick_recovery'][name]['delta_p_f1_vs_clean']:+.4f})",
            flush=True,
        )

    # Heuristic denoise under real noise then pick
    print("[eval] SNR heuristic denoise → pick…", flush=True)
    for snr in ["clean", "0", "-5"]:
        if snr == "clean":
            w_ev = ev_w.astype(np.float32)
        else:
            w_ev = np.stack(
                [add_real_noise(ev_w[i], int(y_ev["p_idx"][i]), pool_w[i], float(snr)) for i in range(n_ev)]
            ).astype(np.float32)
        waves = np.concatenate([w_ev, only_w.astype(np.float32)], 0)
        row = {"raw": pick_f1(picker, waves, y, device)}
        for name, model in models.items():
            t_mid = max(1, model.timesteps // 2)
            den = denoise_heuristic(model, waves, device, t_mid)
            row[name] = pick_f1(picker, den, y, device)
            row[f"{name}_delta_p_vs_raw"] = float(row[name]["p_f1"] - row["raw"]["p_f1"])
        report["pick_snr_heuristic"][snr] = row
        print(
            f"  snr={snr}: raw P={row['raw']['p_f1']:.4f} "
            f"huygens={row['huygens']['p_f1']:.4f} (Δ{row['huygens_delta_p_vs_raw']:+.4f}) "
            f"gauss={row['gaussian']['p_f1']:.4f} (Δ{row['gaussian_delta_p_vs_raw']:+.4f})",
            flush=True,
        )

    # Verdict sketch
    h_mse = report["recon"]["huygens"]["t_random"]["mse_mean"]
    g_mse = report["recon"]["gaussian"]["t_random"]["mse_mean"]
    h_d5 = report["pick_snr_heuristic"]["-5"]["huygens_delta_p_vs_raw"]
    g_d5 = report["pick_snr_heuristic"]["-5"]["gaussian_delta_p_vs_raw"]
    report["verdict"] = {
        "recon_winner": "huygens" if h_mse < g_mse - 1e-4 else ("gaussian" if g_mse < h_mse - 1e-4 else "tie"),
        "mse_huygens": h_mse,
        "mse_gaussian": g_mse,
        "snr_m5_delta_huygens": h_d5,
        "snr_m5_delta_gaussian": g_d5,
        "note": (
            "Recovery metrics test in-distribution reverse of each forward. "
            "SNR heuristic denoise is exploratory (encode noisy → reverse), not a committed inference API."
        ),
    }

    (args.output_dir / "compare.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# HDD pilot v1 — Huygens vs Gaussian",
        "",
        f"- Recon MSE (rand t): huygens **{h_mse:.4f}** vs gaussian **{g_mse:.4f}** → **{report['verdict']['recon_winner']}**",
        f"- Clean pick baseline P F1: {report['pick_recovery']['clean_baseline']['p_f1']:.4f}",
        f"- After degrade+reverse@T: huygens ΔP={report['pick_recovery']['huygens']['delta_p_f1_vs_clean']:+.4f}, "
        f"gaussian ΔP={report['pick_recovery']['gaussian']['delta_p_f1_vs_clean']:+.4f}",
        f"- Real-noise −5 dB heuristic denoise ΔP vs raw: huygens **{h_d5:+.4f}**, gaussian **{g_d5:+.4f}**",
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
