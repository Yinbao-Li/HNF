#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local physical-degradation diffusion around P (HDD local track).

Train on a short window centered near P. Soft-paste objective matches inference:
  ŝ_soft = mix * reverse(y) + (1-mix) * y  →  supervise ŝ_soft ≈ s

  python studies/hdd/tools/train_local_hdd.py --device cuda --mode huygens --train-mix 0.35
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

_HDD = Path(__file__).resolve().parents[1]
_REPO = _HDD.parents[1]
sys.path.insert(0, str(_REPO))

from studies.hdd.huygens_degradation import HuygensDegradationDiffusion, load_c2f_huygens_into  # noqa: E402
from studies.hdd.local_window import clamp_centers, crop_windows, gt_or_jitter_centers  # noqa: E402
from studies.hdd.sensor_noise import mix_real_noise, normalize_btc, snr_db_to_t  # noqa: E402
from hnf.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from common.train_stead_picking import move_batch_to_device  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=_HDD / "outputs" / "local_smoke")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--samples-per-epoch", type=int, default=8000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=4)
    p.add_argument("--dim", type=int, default=96)
    p.add_argument("--mode", choices=["huygens", "gaussian"], default="huygens")
    p.add_argument("--freeze-huygens", action="store_true", default=True)
    p.add_argument("--no-freeze-huygens", action="store_false", dest="freeze_huygens")
    p.add_argument("--h-mix-alpha", type=float, default=0.35)
    p.add_argument("--physics-prob", type=float, default=0.7)
    p.add_argument("--id-weight", type=float, default=0.5)
    p.add_argument("--win-sec", type=float, default=4.0)
    p.add_argument("--sample-rate", type=float, default=100.0)
    p.add_argument("--center-jitter", type=int, default=40)
    p.add_argument("--init-c2f-huygens", type=Path, default=_REPO / "outputs/stead_c2f_imp_RSP/last.pt")
    p.add_argument("--no-init-c2f", action="store_true")
    p.add_argument("--max-train-events", type=int, default=20000)
    p.add_argument("--max-train-noise", type=int, default=10000)
    p.add_argument("--max-val", type=int, default=1000)
    p.add_argument("--snr-db-min", type=float, default=-5.0)
    p.add_argument("--snr-db-max", type=float, default=15.0)
    p.add_argument(
        "--train-mix",
        type=float,
        default=1.0,
        help="Soft paste weight on reverse output; loss uses mix*hat+(1-mix)*y ≈ s",
    )
    p.add_argument("--forward-style", choices=["markov", "sde"], default="markov")
    return p.parse_args()


def soft_pred(hat: torch.Tensor, y: torch.Tensor, mix: float) -> torch.Tensor:
    m = float(mix)
    if m >= 1.0:
        return hat
    if m <= 0.0:
        return y
    return m * hat + (1.0 - m) * y


def win_lens(args):
    fine = int(round(args.win_sec * args.sample_rate))
    # prefer divisible coarse
    coarse = max(50, fine // 4)
    while fine % coarse != 0 and coarse > 25:
        coarse -= 1
    return fine, coarse


def make_local_batch(batch_ev, batch_nz, args, device, fine_len, train: bool):
    s_full = normalize_btc(batch_ev["x"])
    n_full = normalize_btc(batch_nz["x"])
    b, t, _ = s_full.shape
    snr = torch.empty(b, device=device).uniform_(args.snr_db_min, args.snr_db_max)
    p_idx = batch_ev.get("p_idx")
    if p_idx is None:
        p_idx = torch.full((b,), t // 3, device=device, dtype=torch.long)
    else:
        p_idx = p_idx.to(device)
    y_full = normalize_btc(mix_real_noise(s_full, n_full, snr, p_idx))
    jitter = int(args.center_jitter) if train else 0
    centers = gt_or_jitter_centers(p_idx, t, jitter=jitter)
    starts = clamp_centers(centers, t, fine_len)
    s = normalize_btc(crop_windows(s_full, starts, fine_len))
    y = normalize_btc(crop_windows(y_full, starts, fine_len))
    t_steps = snr_db_to_t(snr, args.timesteps, args.snr_db_min, args.snr_db_max)
    return s, y, t_steps, starts


@torch.no_grad()
def eval_local(model, ev_loader, nz_loader, device, args, fine_len):
    model.eval()
    tot, n = 0.0, 0
    nz_iter = iter(nz_loader)
    for batch_ev in ev_loader:
        try:
            batch_nz = next(nz_iter)
        except StopIteration:
            nz_iter = iter(nz_loader)
            batch_nz = next(nz_iter)
        batch_ev = move_batch_to_device(batch_ev, device)
        batch_nz = move_batch_to_device(batch_nz, device)
        s, y, t_steps, _ = make_local_batch(batch_ev, batch_nz, args, device, fine_len, train=False)
        out = model(s, t_steps=t_steps, x_obs=y, apply_huygens=False)
        pred = soft_pred(out["x_hat"], y, args.train_mix)
        tot += float(torch.mean((pred - s) ** 2).item()) * s.size(0)
        n += s.size(0)
    return {"mse": tot / max(n, 1)}


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fine_len, coarse_len = win_lens(args)
    duration_sec = fine_len / args.sample_rate
    (args.output_dir / "args.json").write_text(
        json.dumps({**vars(args), "fine_len": fine_len, "coarse_len": coarse_len}, indent=2, default=str)
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = HuygensDegradationDiffusion(
        fine_len=fine_len,
        coarse_len=coarse_len,
        timesteps=args.timesteps,
        dim=args.dim,
        mode=args.mode,
        freeze_huygens=args.freeze_huygens,
        n_huygens_blocks=1,
        h_mix_alpha=args.h_mix_alpha if args.mode == "huygens" else 0.0,
        physics_prob=args.physics_prob if args.mode == "huygens" else 0.0,
        forward_style=args.forward_style,
        duration_sec=duration_sec,
        local_window_sec=min(2.0, duration_sec),
        wave_speed=6.25,
    ).to(device)

    c2f_info = None
    if args.mode == "huygens" and not args.no_init_c2f and args.dim == 96 and Path(args.init_c2f_huygens).is_file():
        c2f_info = load_c2f_huygens_into(model.degrade, args.init_c2f_huygens)
        print(f"[local-hdd] c2f H: {c2f_info}", flush=True)

    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[local-hdd] mode={args.mode} fwd={args.forward_style} win={fine_len} ({duration_sec:.1f}s) "
        f"dim={args.dim} α={args.h_mix_alpha} train_mix={args.train_mix} "
        f"trainable={n_tr:,}/{n_all:,} device={device}",
        flush=True,
    )

    train_ev = STEADPickingDataset(
        "train", seq_len=6000, max_event_traces=args.max_train_events, max_noise_traces=0,
        seed=args.seed, augment=False, load_geometry=False,
    )
    train_nz = STEADPickingDataset(
        "train", seq_len=6000, max_event_traces=0, max_noise_traces=args.max_train_noise,
        seed=args.seed + 1, augment=False, load_geometry=False,
    )
    val_ev = STEADPickingDataset(
        "val", seq_len=6000, max_event_traces=max(args.max_val // 2, 1), max_noise_traces=0,
        seed=args.seed, augment=False, load_geometry=False,
    )
    val_nz = STEADPickingDataset(
        "val", seq_len=6000, max_event_traces=0, max_noise_traces=max(args.max_val // 2, 1),
        seed=args.seed + 1, augment=False, load_geometry=False,
    )

    pin = device.type == "cuda"
    train_ev_loader = DataLoader(
        train_ev, batch_size=args.batch_size,
        sampler=RandomSampler(train_ev, replacement=True, num_samples=args.samples_per_epoch),
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    train_nz_loader = DataLoader(
        train_nz, batch_size=args.batch_size,
        sampler=RandomSampler(train_nz, replacement=True, num_samples=args.samples_per_epoch),
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    val_ev_loader = DataLoader(val_ev, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    val_nz_loader = DataLoader(
        val_nz, batch_size=args.batch_size,
        sampler=RandomSampler(val_nz, replacement=True, num_samples=max(len(val_ev), args.batch_size)),
        num_workers=args.num_workers,
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    history, best = [], {"mse": 1e9}

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run, n = 0.0, 0
        for batch_ev, batch_nz in zip(train_ev_loader, train_nz_loader):
            batch_ev = move_batch_to_device(batch_ev, device)
            batch_nz = move_batch_to_device(batch_nz, device)
            s, y, t_steps, _ = make_local_batch(batch_ev, batch_nz, args, device, fine_len, train=True)
            opt.zero_grad(set_to_none=True)
            out = model(s, t_steps=t_steps, x_obs=y)
            # Align train with soft-paste inference: supervise blended prediction.
            out_soft = dict(out)
            out_soft["x_hat"] = soft_pred(out["x_hat"], y, args.train_mix)
            loss = model.reconstruction_loss(s, out_soft, id_weight=args.id_weight)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss.detach()) * s.size(0)
            n += s.size(0)
        tr = run / max(n, 1)
        val = eval_local(model, val_ev_loader, val_nz_loader, device, args, fine_len)
        row = {"epoch": ep, "train_loss": tr, "val_mse": val["mse"], "sec": time.time() - t0}
        history.append(row)
        print(f"ep{ep:02d} loss={tr:.4f} val_mse={val['mse']:.4f} ({row['sec']:.0f}s)", flush=True)
        ckpt = {
            "epoch": ep,
            "state_dict": model.state_dict(),
            "args": {**vars(args), "fine_len": fine_len, "coarse_len": coarse_len, "duration_sec": duration_sec},
            "val": val,
            "history": history,
            "objective": f"local_p_window_{args.forward_style}",
            "c2f_huygens": c2f_info,
        }
        torch.save(ckpt, args.output_dir / "last.pt")
        if val["mse"] < best["mse"]:
            best = {"mse": val["mse"], "epoch": ep}
            torch.save(ckpt, args.output_dir / "best.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))

    summary = {
        "objective": f"local_p_window_{args.forward_style}",
        "mode": args.mode,
        "forward_style": args.forward_style,
        "train_mix": args.train_mix,
        "fine_len": fine_len,
        "best": best,
        "history": history,
        "n_trainable": n_tr,
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] best={best} → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
