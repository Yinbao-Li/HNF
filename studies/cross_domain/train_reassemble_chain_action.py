#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direction-1: joint-chain ordered-propagation action heads on REASSEMBLE.

  python studies/cross_domain/train_reassemble_chain_action.py --model huygens --epochs 30
  python studies/cross_domain/train_reassemble_chain_action.py --model free
  python studies/cross_domain/train_reassemble_chain_action.py --model mlp
  python studies/cross_domain/train_reassemble_chain_action.py --model jtr
  python studies/cross_domain/train_reassemble_chain_action.py --model none   # chain tokens, no wave block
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

from hnf.chain_action import build_action_head  # noqa: E402
from hnf.reassemble_action_dataset import (  # noqa: E402
    ReassembleActionDataset,
    names_with_joint_pos,
)
from hnf.reassemble_dataset import carve_val, load_split_names  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=["huygens", "free", "none", "mlp", "jtr", "thuygens", "tfree", "ttr"],
        default="huygens",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hist", type=int, default=100)
    p.add_argument("--act", type=int, default=25)
    p.add_argument("--samples-per-epoch", type=int, default=12000)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-train-files", type=int, default=24, help="wait/require at least this many train npz with joint_pos")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sse = saj = sag = end = cv = cv_end = n = 0.0
    per_j = np.zeros(7, dtype=np.float64)
    per_j_n = 0.0
    for batch in loader:
        jh = batch["joint_hist"].to(device)
        gh = batch["global_hist"].to(device)
        out = model(jh, gh)
        dq, dg = batch["action_dq"].to(device), batch["action_grip"].to(device)
        err = (out["action_dq"] - dq).pow(2)
        sse += float(err.mean() + (out["action_grip"] - dg).pow(2).mean())
        saj += float(err.mean())
        sag += float((out["action_grip"] - dg).pow(2).mean())
        end += float(err[:, -1].mean())
        if "qvel0" in batch:
            k = torch.arange(1, dq.size(1) + 1, device=dq.device, dtype=dq.dtype)
            base = batch["qvel0"].to(device).unsqueeze(1) * k.view(1, -1, 1) * 0.02
            cv += float((base - dq).pow(2).mean())
            cv_end += float((base[:, -1] - dq[:, -1]).pow(2).mean())
        per_j += err.mean(dim=(0, 1)).detach().cpu().numpy()
        per_j_n += 1
        n += 1
    per_j /= max(per_j_n, 1)
    return {
        "mse": sse / max(n, 1),
        "mse_dq": saj / max(n, 1),
        "mse_grip": sag / max(n, 1),
        "mse_dq_per_joint": per_j.tolist(),
        "rmse_dq": math.sqrt(saj / max(n, 1)),
        "rmse_end": math.sqrt(end / max(n, 1)),
        "cv_rmse_dq": math.sqrt(cv / max(n, 1)),
        "cv_rmse_end": math.sqrt(cv_end / max(n, 1)),
    }


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = Path(f"outputs/reassemble_action/{args.model}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_all = names_with_joint_pos(load_split_names("train"))
    test_names = names_with_joint_pos(load_split_names("test"))
    if len(train_all) < args.min_train_files:
        raise SystemExit(
            f"only {len(train_all)} train files have joint_pos (need ≥{args.min_train_files}). "
            "Run: python studies/cross_domain/reassemble_backfill_joint_pos.py --split train --limit 40"
        )
    train_names, val_names = carve_val(train_all, frac=0.15, seed=args.seed)
    # keep test only files that are ready; disclose count
    (args.output_dir / "splits.json").write_text(
        json.dumps(
            {
                "train": train_names,
                "val": val_names,
                "test": test_names,
                "n_train_files_with_joint_pos": len(train_all),
                "n_test_files_with_joint_pos": len(test_names),
            },
            indent=2,
        )
    )
    print(
        f"[chain] model={args.model} train_files={len(train_names)} val_files={len(val_names)} "
        f"test_files={len(test_names)}",
        flush=True,
    )

    cache: dict = {}
    train_ds = ReassembleActionDataset(
        train_names, hist=args.hist, act=args.act, samples_per_epoch=args.samples_per_epoch,
        augment=True, seed=args.seed, cache=cache, stride=10,
    )
    val_ds = ReassembleActionDataset(
        val_names, hist=args.hist, act=args.act, augment=False, seed=args.seed + 1, cache=cache, stride=20,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    model = build_action_head(args.model, hist=args.hist, j=7, g=8, act=args.act).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[chain] params={n_params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    (args.output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    best = {"rmse_end": 1e9}
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_ds.set_epoch(epoch)
        total, n = 0.0, 0
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / max(args.epochs, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        for batch in train_loader:
            jh = batch["joint_hist"].to(device)
            gh = batch["global_hist"].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(jh, gh)
            loss = F.mse_loss(out["action_dq"], batch["action_dq"].to(device))
            loss = loss + 0.5 * F.mse_loss(out["action_grip"], batch["action_grip"].to(device))
            # light propose deep-supervision (keeps physics path from collapsing)
            if "propose_dq" in out and args.model in {"huygens", "free", "none", "thuygens", "tfree"}:
                loss = loss + 0.2 * F.mse_loss(out["propose_dq"], batch["action_dq"].to(device))
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            n += 1
        va = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "loss": total / max(n, 1), "lr": lr, **va, "sec": time.time() - t0}
        history.append(row)
        print(
            f"ep{epoch:02d} loss={row['loss']:.5f} val_rmse={va['rmse_dq']:.5f} "
            f"end={va['rmse_end']:.5f} cv_end={va['cv_rmse_end']:.5f} ({row['sec']:.0f}s)",
            flush=True,
        )
        torch.save({"state_dict": model.state_dict(), "args": vars(args), "epoch": epoch}, args.output_dir / "last.pt")
        if va["rmse_end"] < best.get("rmse_end", 1e9):
            best = {"epoch": epoch, **va}
            torch.save(
                {"state_dict": model.state_dict(), "args": vars(args), "best": best, "epoch": epoch},
                args.output_dir / "best.pt",
            )
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(
        f"[chain] best ep{best.get('epoch')} rmse_end={best['rmse_end']:.5f} "
        f"rmse_dq={best['rmse_dq']:.5f}",
        flush=True,
    )
    # one-shot test with best
    if test_names:
        test_ds = ReassembleActionDataset(
            test_names, hist=args.hist, act=args.act, augment=False, seed=99, cache=cache, stride=20,
        )
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        ckpt = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        te = evaluate(model, test_loader, device)
        (args.output_dir / "test.json").write_text(json.dumps(te, indent=2))
        print(
            f"[chain] TEST rmse_dq={te['rmse_dq']:.5f} end={te['rmse_end']:.5f} "
            f"cv_end={te['cv_rmse_end']:.5f} per_joint={np.array(te['mse_dq_per_joint']).round(6).tolist()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
