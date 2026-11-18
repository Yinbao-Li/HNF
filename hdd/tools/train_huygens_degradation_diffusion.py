#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train HDD: recover event from sensor noise and/or hard physics corruptions.

  python hdd/tools/train_huygens_degradation_diffusion.py --device cuda --epochs 2 \
    --obs-mode hard_physics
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
_REPO = _HDD.parent
sys.path.insert(0, str(_REPO))

from hdd.huygens_degradation import (  # noqa: E402
    HuygensDegradationDiffusion,
    load_c2f_huygens_into,
)
from hdd.hard_physics_obs import corrupt_batch  # noqa: E402
from hdd.sensor_noise import mix_real_noise, normalize_btc, snr_db_to_t  # noqa: E402
from hnf.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from tools.train_stead_picking import move_batch_to_device  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=_HDD / "outputs" / "smoke_v4")
    p.add_argument(
        "--obs-mode",
        choices=["sensor", "hard_physics", "both"],
        default="sensor",
        help="sensor=STEAD noise; hard_physics=reverb/response/…; both=hard then noise",
    )
    p.add_argument("--hard-n-ops", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--samples-per-epoch", type=int, default=8000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=4)
    p.add_argument("--dim", type=int, default=96)
    p.add_argument("--mode", choices=["huygens", "gaussian"], default="huygens")
    p.add_argument("--freeze-huygens", action="store_true", default=True)
    p.add_argument("--no-freeze-huygens", action="store_false", dest="freeze_huygens")
    p.add_argument("--n-huygens-blocks", type=int, default=1)
    p.add_argument("--h-mix-alpha", type=float, default=0.25)
    p.add_argument("--physics-prob", type=float, default=0.5)
    p.add_argument("--id-weight", type=float, default=0.5)
    p.add_argument(
        "--init-c2f-huygens",
        type=Path,
        default=_REPO / "outputs/stead_c2f_imp_RSP/last.pt",
    )
    p.add_argument("--no-init-c2f", action="store_true")
    p.add_argument("--max-train-events", type=int, default=20000)
    p.add_argument("--max-train-noise", type=int, default=10000)
    p.add_argument("--max-val", type=int, default=1000)
    p.add_argument("--snr-db-min", type=float, default=-5.0)
    p.add_argument("--snr-db-max", type=float, default=15.0)
    p.add_argument("--t-from-snr", action="store_true", default=True)
    p.add_argument("--no-t-from-snr", action="store_false", dest="t_from_snr")
    p.add_argument("--mix-prob", type=float, default=1.0)
    return p.parse_args()


def make_obs(batch_ev, batch_nz, args, device):
    s = normalize_btc(batch_ev["x"])
    n = normalize_btc(batch_nz["x"])
    b = s.size(0)
    snr = torch.empty(b, device=device).uniform_(args.snr_db_min, args.snr_db_max)
    p_idx = batch_ev.get("p_idx")
    if p_idx is None:
        p_idx = torch.full((b,), -1, device=device, dtype=torch.long)
    else:
        p_idx = p_idx.to(device)
    s_idx = batch_ev.get("s_idx")
    if s_idx is None:
        s_idx = torch.full((b,), -1, device=device, dtype=torch.long)
    else:
        s_idx = s_idx.to(device)

    y = s.clone()
    if args.obs_mode in ("hard_physics", "both"):
        y = corrupt_batch(
            y,
            p_idx,
            s_idx,
            noise_btc=n if args.obs_mode == "both" else None,
            snr_db=snr if args.obs_mode == "both" else None,
            seed=int(torch.randint(0, 2**31 - 1, (1,)).item()),
            n_ops=int(args.hard_n_ops),
            add_sensor_noise=args.obs_mode == "both",
        )
        if args.obs_mode == "hard_physics" and float(args.mix_prob) > 0:
            # optional light sensor noise on top of hard physics
            mix_mask = torch.rand(b, device=device) < float(args.mix_prob)
            if mix_mask.any():
                y = y.clone()
                y[mix_mask] = mix_real_noise(
                    y[mix_mask], n[mix_mask], snr[mix_mask], p_idx[mix_mask]
                )
    else:
        mix_mask = torch.rand(b, device=device) < float(args.mix_prob)
        if mix_mask.any():
            y = y.clone()
            y[mix_mask] = mix_real_noise(
                s[mix_mask], n[mix_mask], snr[mix_mask], p_idx[mix_mask]
            )

    y = normalize_btc(y)
    if args.t_from_snr:
        t_steps = snr_db_to_t(snr, args.timesteps, args.snr_db_min, args.snr_db_max)
    else:
        t_steps = torch.randint(1, args.timesteps + 1, (b,), device=device)
    return s, y, t_steps


@torch.no_grad()
def eval_denoise(model, ev_loader, nz_loader, device, args):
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
        s, y, t_steps = make_obs(batch_ev, batch_nz, args, device)
        # Match inference: no Huygens on eval MSE.
        out = model(s, t_steps=t_steps, x_obs=y, apply_huygens=False)
        mse = torch.mean((out["x_hat"] - s) ** 2).item()
        tot += mse * s.size(0)
        n += s.size(0)
    return {"mse": tot / max(n, 1)}


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = _HDD / "results" / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = HuygensDegradationDiffusion(
        timesteps=args.timesteps,
        dim=args.dim,
        mode=args.mode,
        freeze_huygens=args.freeze_huygens,
        n_huygens_blocks=args.n_huygens_blocks,
        h_mix_alpha=args.h_mix_alpha if args.mode == "huygens" else 0.0,
        physics_prob=args.physics_prob if args.mode == "huygens" else 0.0,
    ).to(device)

    c2f_info = None
    if args.mode == "huygens" and not args.no_init_c2f and args.init_c2f_huygens is not None:
        if args.dim != 96:
            print(f"[warn] c2f Huygens is dim=96; got dim={args.dim} — skip load", flush=True)
        elif Path(args.init_c2f_huygens).is_file():
            c2f_info = load_c2f_huygens_into(model.degrade, args.init_c2f_huygens)
            print(f"[hdd] loaded c2f Huygens: {c2f_info}", flush=True)
        else:
            print(f"[warn] missing c2f ckpt {args.init_c2f_huygens}", flush=True)

    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[hdd] mode={args.mode} obs={args.obs_mode} dim={args.dim} α={args.h_mix_alpha} "
        f"phys_p={args.physics_prob} params={n_all:,} trainable={n_tr:,} T={args.timesteps} device={device}",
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
    if len(train_ev) == 0 or len(train_nz) == 0:
        raise RuntimeError(f"empty pools: events={len(train_ev)} noise={len(train_nz)}")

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

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4
    )
    history = []
    best = {"mse": 1e9}

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run, n = 0.0, 0
        for batch_ev, batch_nz in zip(train_ev_loader, train_nz_loader):
            batch_ev = move_batch_to_device(batch_ev, device)
            batch_nz = move_batch_to_device(batch_nz, device)
            s, y, t_steps = make_obs(batch_ev, batch_nz, args, device)
            opt.zero_grad(set_to_none=True)
            out = model(s, t_steps=t_steps, x_obs=y)
            loss = model.reconstruction_loss(s, out, id_weight=args.id_weight)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss.detach()) * s.size(0)
            n += s.size(0)
        tr_loss = run / max(n, 1)
        val = eval_denoise(model, val_ev_loader, val_nz_loader, device, args)
        row = {"epoch": ep, "train_loss": tr_loss, "val_mse": val["mse"], "sec": time.time() - t0}
        history.append(row)
        print(f"ep{ep:02d} loss={tr_loss:.4f} val_mse={val['mse']:.4f} ({row['sec']:.0f}s)", flush=True)
        ckpt = {
            "epoch": ep,
            "state_dict": model.state_dict(),
            "args": vars(args),
            "val": val,
            "history": history,
            "objective": f"recover_event_obs_{args.obs_mode}",
            "c2f_huygens": c2f_info,
        }
        torch.save(ckpt, args.output_dir / "last.pt")
        if val["mse"] < best["mse"]:
            best = {"mse": val["mse"], "epoch": ep}
            torch.save(ckpt, args.output_dir / "best.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))

    summary = {
        "project": "huygens_degradation_diffusion",
        "paper": "HDD (new; not TGRS)",
        "objective": f"recover_event_obs_{args.obs_mode}",
        "mode": args.mode,
        "obs_mode": args.obs_mode,
        "best": best,
        "history": history,
        "n_params": n_all,
        "n_trainable": n_tr,
        "c2f_huygens": c2f_info,
        "h_mix_alpha": args.h_mix_alpha,
        "physics_prob": args.physics_prob,
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "README.md").write_text(
        f"# HDD smoke ({args.obs_mode})\n\n"
        f"mode={args.mode} obs={args.obs_mode} best_val_mse={best['mse']:.4f} ep={best.get('epoch')}\n"
    )
    print(f"[done] best={best} → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
