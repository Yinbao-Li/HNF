#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train / evaluate contact+lift onset pickers on REASSEMBLE.

Models:
  c2f   – CoarseToFineHuygensPicker (p=contact, s=lift), propose_refine fusion
  free  – same with propagation=free (kernel ablation)
  unet  – PhaseNet-style U-Net, same I/O

  python studies/cross_domain/train_reassemble_onset.py --model c2f --epochs 30
  python studies/cross_domain/train_reassemble_onset.py --model unet --epochs 30
  python studies/cross_domain/train_reassemble_onset.py --eval-stream --ckpt outputs/reassemble/c2f/best.pt --split val
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hnf.picking_coarse_to_fine import build_c2f_picker  # noqa: E402
from hnf.reassemble_dataset import (  # noqa: E402
    FS,
    ReassembleOnsetDataset,
    build_catalog,
    carve_val,
    load_recording,
    load_split_names,
)
from studies.cross_domain.reassemble_eval import eval_stream, peak_picks  # noqa: E402


class PhaseNetUNet(nn.Module):
    """Compact PhaseNet-style U-Net: (B,T,C) → det, p, s logits."""

    def __init__(self, channels: int = 8, fine_len: int = 800, base: int = 16):
        super().__init__()
        self.fine_len = fine_len
        c = channels
        self.enc1 = nn.Sequential(nn.Conv1d(c, base, 7, padding=3), nn.ReLU(), nn.Conv1d(base, base, 7, padding=3), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv1d(base, base * 2, 7, stride=2, padding=3), nn.ReLU(), nn.Conv1d(base * 2, base * 2, 7, padding=3), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv1d(base * 2, base * 4, 7, stride=2, padding=3), nn.ReLU(), nn.Conv1d(base * 4, base * 4, 7, padding=3), nn.ReLU())
        self.enc4 = nn.Sequential(nn.Conv1d(base * 4, base * 8, 7, stride=2, padding=3), nn.ReLU(), nn.Conv1d(base * 8, base * 8, 7, padding=3), nn.ReLU())
        self.up3 = nn.ConvTranspose1d(base * 8, base * 4, 4, stride=2, padding=1)
        self.dec3 = nn.Sequential(nn.Conv1d(base * 8, base * 4, 7, padding=3), nn.ReLU())
        self.up2 = nn.ConvTranspose1d(base * 4, base * 2, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(nn.Conv1d(base * 4, base * 2, 7, padding=3), nn.ReLU())
        self.up1 = nn.ConvTranspose1d(base * 2, base, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(nn.Conv1d(base * 2, base, 7, padding=3), nn.ReLU())
        self.head = nn.Conv1d(base, 2, 1)
        self.det = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(base * 8, 1))

    def forward(self, x, t=None, **_):
        del t
        h = x.transpose(1, 2)  # (B,C,T)
        e1 = self.enc1(h)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d3 = self.dec3(torch.cat([self._match(self.up3(e4), e3), e3], 1))
        d2 = self.dec2(torch.cat([self._match(self.up2(d3), e2), e2], 1))
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), e1), e1], 1))
        logits = self.head(d1)  # (B,2,T)
        if logits.size(-1) != self.fine_len:
            logits = F.interpolate(logits, size=self.fine_len, mode="linear", align_corners=False)
        return {"p": logits[:, 0], "s": logits[:, 1], "det": self.det(e4).squeeze(-1),
                "p_wave": logits[:, 0], "s_wave": logits[:, 1], "p_ref": logits[:, 0] * 0, "s_ref": logits[:, 1] * 0}

    @staticmethod
    def _match(a, b):
        if a.size(-1) != b.size(-1):
            a = F.interpolate(a, size=b.size(-1), mode="linear", align_corners=False)
        return a


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["c2f", "free", "unet"], default="c2f")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--samples-per-epoch", type=int, default=8000)
    p.add_argument("--fine-len", type=int, default=800)
    p.add_argument("--coarse-len", type=int, default=100)
    p.add_argument("--duration-sec", type=float, default=8.0)
    p.add_argument("--local-window-sec", type=float, default=2.0)
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--label-sigma-sec", type=float, default=0.15)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--pick-tolerance-sec", type=float, default=0.2)
    p.add_argument("--pick-pos-weight", type=float, default=8.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-stream", action="store_true")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--hop-sec", type=float, default=2.0)
    return p.parse_args()


def build_model(args) -> nn.Module:
    if args.model == "unet":
        return PhaseNetUNet(channels=args.channels, fine_len=args.fine_len)
    return build_c2f_picker(
        fine_len=args.fine_len,
        coarse_len=args.coarse_len,
        channels=args.channels,
        duration_sec=args.duration_sec,
        local_window_sec=args.local_window_sec,
        fusion="propose_refine",
        refine_max=4.0,
        refine_pool_sec=0.2,
        gate_floor=0.0,
        propagation="free" if args.model == "free" else "huygens",
        principle="huygens_fresnel",
        vp=2.0,
        vs=1.0,
        gamma=0.5,
        omega=0.3,
        num_shared_layers=2,
        num_branch_layers=2,
        embed_dim=64,
        skip_dim=48,
        mid_dim=48,
        pick_head_hidden=32,
        pick_head_layers=3,
    )


@torch.no_grad()
def window_metrics(model, loader, device, thr: float, tol_s: float, duration_sec: float, fine_len: int):
    model.eval()
    tol = max(1, int(round(tol_s * fine_len / duration_sec)))
    stats = {k: {"tp": 0, "fp": 0, "fn": 0} for k in ("p", "s")}
    for batch in loader:
        x = batch["x"].to(device)
        out = model(x)
        for key, tgt_idx, valid in (
            ("p", batch["p_idx"], batch["p_valid"]),
            ("s", batch["s_idx"], batch["s_valid"]),
        ):
            prob = torch.sigmoid(out[key]).cpu().numpy()
            for i in range(len(prob)):
                if float(valid[i]) < 0.5:
                    # count false peaks on empty
                    pk = peak_picks(prob[i], thr, 0.4, FS)
                    stats[key]["fp"] += len(pk)
                    continue
                pk = peak_picks(prob[i], thr, 0.4, FS)
                gt = float(tgt_idx[i]) / FS
                if len(pk) == 0:
                    stats[key]["fn"] += 1
                    continue
                # take best peak
                j = int(np.argmin(np.abs(pk - gt)))
                if abs(pk[j] - gt) <= tol_s:
                    stats[key]["tp"] += 1
                    stats[key]["fp"] += len(pk) - 1
                else:
                    stats[key]["fn"] += 1
                    stats[key]["fp"] += len(pk)
    out = {}
    for k, s in stats.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        out[f"{k}_f1"] = 2 * p * r / max(p + r, 1e-12)
        out[f"{k}_p"], out[f"{k}_r"] = p, r
    out["pick_focus"] = 0.6 * out["p_f1"] + 0.4 * out["s_f1"]
    return out


def train_one_epoch(model, loader, opt, device, args, epoch, epochs):
    model.train()
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    total, n = 0.0, 0
    pw = torch.tensor(args.pick_pos_weight, device=device)
    warm = min(1.0, epoch / max(3, 1))
    for batch in loader:
        x = batch["x"].to(device)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        lp = F.binary_cross_entropy_with_logits(out["p"], batch["p_target"].to(device), pos_weight=pw)
        ls = F.binary_cross_entropy_with_logits(out["s"], batch["s_target"].to(device), pos_weight=pw)
        ld = F.binary_cross_entropy_with_logits(out["det"], batch["det"].to(device))
        loss = lp + ls + 0.5 * ld
        if not torch.isfinite(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.detach())
        n += 1
    lr = args.lr * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / max(epochs, 1)))
    for g in opt.param_groups:
        g["lr"] = lr * warm if epoch <= 3 else lr
    return {"loss": total / max(n, 1), "lr": opt.param_groups[0]["lr"]}


@torch.no_grad()
def stream_predict(model, names, device, args) -> dict[str, dict[str, np.ndarray]]:
    model.eval()
    T = args.fine_len
    hop = max(1, int(round(args.hop_sec * FS)))
    preds = {}
    for n in names:
        rec = load_recording(n)
        x = rec["x"]  # (C, nT)
        nT = x.shape[1]
        # accumulate max prob over hops
        acc_p = np.zeros(nT, dtype=np.float32)
        acc_s = np.zeros(nT, dtype=np.float32)
        starts = list(range(0, max(1, nT - T + 1), hop))
        if starts[-1] != nT - T and nT >= T:
            starts.append(nT - T)
        batch_x = []
        batch_st = []
        for st in starts:
            seg = x[:, st : st + T]
            if seg.shape[1] < T:
                seg = np.pad(seg, ((0, 0), (0, T - seg.shape[1])), mode="edge")
            mu = seg.mean(1, keepdims=True)
            sd = seg.std(1, keepdims=True).clip(1e-6)
            seg = (seg - mu) / sd
            batch_x.append(seg.T)
            batch_st.append(st)
            if len(batch_x) == args.batch_size or st == starts[-1]:
                xb = torch.from_numpy(np.stack(batch_x)).float().to(device)
                out = model(xb)
                pp = torch.sigmoid(out["p"]).cpu().numpy()
                sp = torch.sigmoid(out["s"]).cpu().numpy()
                for j, s0 in enumerate(batch_st):
                    L = min(T, nT - s0)
                    acc_p[s0 : s0 + L] = np.maximum(acc_p[s0 : s0 + L], pp[j, :L])
                    acc_s[s0 : s0 + L] = np.maximum(acc_s[s0 : s0 + L], sp[j, :L])
                batch_x, batch_st = [], []
        preds[n] = {
            "contact": peak_picks(acc_p, args.pick_threshold, 0.5, FS),
            "lift": peak_picks(acc_s, args.pick_threshold, 0.5, FS),
        }
    return preds


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = Path(f"outputs/reassemble/{args.model}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_all = load_split_names("train")
    train_names, val_names = carve_val(train_all, seed=args.seed)
    test_names = load_split_names("test")
    (args.output_dir / "splits.json").write_text(
        json.dumps({"train": train_names, "val": val_names, "test": test_names}, indent=2)
    )
    print(f"[reassemble] train={len(train_names)} val={len(val_names)} test={len(test_names)} model={args.model}", flush=True)

    cache: dict = {}
    if args.eval_stream:
        ckpt_path = args.ckpt or (args.output_dir / "best.pt")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "args" in ckpt:
            for k in ("fine_len", "coarse_len", "duration_sec", "channels", "model", "pick_threshold"):
                if k in ckpt["args"]:
                    setattr(args, k, ckpt["args"][k])
        model = build_model(args).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        names = val_names if args.split == "val" else test_names
        print(f"[stream] split={args.split} n={len(names)} ckpt={ckpt_path}", flush=True)
        preds = stream_predict(model, names, device, args)
        cat = build_catalog(names)
        metrics = eval_stream(preds, cat, tols=(0.1, 0.2, 0.5), classes=("contact", "lift"))
        out_path = args.output_dir / f"stream_{args.split}.json"
        out_path.write_text(json.dumps(metrics, indent=2))
        for tol, block in metrics["by_tol"].items():
            for cls, m in block.items():
                print(
                    f"  @{tol}s {cls:8s} P={m['precision']:.3f} R={m['recall']:.3f} "
                    f"F1={m['f1']:.3f} fp/h={m['fp_per_hour']:.1f}",
                    flush=True,
                )
        return

    train_ds = ReassembleOnsetDataset(
        train_names,
        seq_len=args.fine_len,
        duration_sec=args.duration_sec,
        label_sigma_sec=args.label_sigma_sec,
        noise_frac=0.3,
        samples_per_epoch=args.samples_per_epoch,
        augment=True,
        seed=args.seed,
        cache=cache,
    )
    val_ds = ReassembleOnsetDataset(
        val_names,
        seq_len=args.fine_len,
        duration_sec=args.duration_sec,
        label_sigma_sec=args.label_sigma_sec,
        noise_frac=0.0,
        samples_per_epoch=0,
        augment=False,
        seed=args.seed + 1,
        cache=cache,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[reassemble] params={n_params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    (args.output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best = {"pick_focus": -1.0}
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, opt, device, args, epoch, args.epochs)
        va = window_metrics(
            model, val_loader, device, args.pick_threshold, args.pick_tolerance_sec,
            args.duration_sec, args.fine_len,
        )
        row = {"epoch": epoch, **tr, **va, "sec": time.time() - t0}
        history.append(row)
        print(
            f"ep{epoch:02d} loss={tr['loss']:.4f} lr={tr['lr']:.2e} "
            f"P_f1={va['p_f1']:.3f} S_f1={va['s_f1']:.3f} focus={va['pick_focus']:.3f} ({row['sec']:.0f}s)",
            flush=True,
        )
        torch.save({"state_dict": model.state_dict(), "args": vars(args), "epoch": epoch}, args.output_dir / "last.pt")
        if va["pick_focus"] > best["pick_focus"]:
            best = {"epoch": epoch, **va}
            torch.save(
                {"state_dict": model.state_dict(), "args": vars(args), "best": best, "epoch": epoch},
                args.output_dir / "best.pt",
            )
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"[reassemble] best ep{best.get('epoch')} focus={best['pick_focus']:.3f}", flush=True)
    # stream eval on val with best ckpt (dev diagnostics only)
    ckpt = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    preds = stream_predict(model, val_names, device, args)
    metrics = eval_stream(preds, build_catalog(val_names), tols=(0.1, 0.2, 0.5))
    (args.output_dir / "stream_val.json").write_text(json.dumps(metrics, indent=2))
    for tol, block in metrics["by_tol"].items():
        for cls, m in block.items():
            print(
                f"  val @{tol}s {cls:8s} P={m['precision']:.3f} R={m['recall']:.3f} "
                f"F1={m['f1']:.3f} fp/h={m['fp_per_hour']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
