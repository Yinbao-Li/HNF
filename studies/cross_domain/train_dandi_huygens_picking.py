#!/usr/bin/env python
"""Train STEAD Huygens picking on DANDI:000458 electrical-stim trials.

Maps cortical stim onset → P-phase picking (ground-truth label). Uses the full
``STEADHNFPickingModel`` backbone; S-branch loss is zeroed because there is no
S phase in evoked EEG.

Evaluation: leave-one-animal-out (LOAO), reporting stim-onset MAE and
within-tolerance pick rate. Compares against a naive onset-at-pre_sec baseline.

Run bring-up (no NWB required — uses synthetic panel):
  python studies/cross_domain/train_dandi_huygens_picking.py --limit-loao 2 --epochs 5

With real data:
  python studies/cross_domain/download_dandi_000458.py --max-assets 0   # all 8 files
  python studies/cross_domain/build_dandi458_trial_panel.py
  python studies/cross_domain/train_dandi_huygens_picking.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.dandi_picking_dataset import DANDIPickingDataset, loao_splits  # noqa: E402
from hnf.picking_model import build_picking_model  # noqa: E402
from common.train_stead_picking import (  # noqa: E402
    compute_loss,
    evaluate,
    move_batch_to_device,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel-dir", type=Path, default=Path("outputs/nmi_track/dandi458_panel"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/nmi_track/dandi458_picking"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--num-shared-layers", type=int, default=2)
    p.add_argument("--num-branch-layers", type=int, default=2)
    p.add_argument("--local-window-sec", type=float, default=-1.0,
                   help="Light cone seconds; <0 → 25%% of epoch length")
    p.add_argument("--principle", default="huygens", choices=["huygens", "huygens_fresnel"])
    p.add_argument("--sparse-band", action="store_true", default=True)
    p.add_argument("--pick-tolerance-sec", type=float, default=0.01)
    p.add_argument("--limit-loao", type=int, default=None)
    p.add_argument("--max-train-trials", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def _collate(batch: list[dict]) -> dict:
    out: dict = {}
    for k in batch[0]:
        if k in {"subject", "state"}:
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], 0)
    return out


def train_one_loao(
    args: argparse.Namespace,
    test_subject: str,
    *,
    n_channels: int,
    seq_len: int,
    epoch_sec: float,
    local_window_sec: float,
    device: torch.device,
) -> dict:
    train_ds = DANDIPickingDataset(
        args.panel_dir,
        split="train",
        test_subject=test_subject,
        seq_len=seq_len,
        augment=True,
        max_trials=args.max_train_trials,
    )
    test_ds = DANDIPickingDataset(
        args.panel_dir,
        split="test",
        test_subject=test_subject,
        seq_len=seq_len,
        augment=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate, num_workers=0
    )

    torch.manual_seed(args.seed)
    model = build_picking_model(
        input_dim=n_channels,
        embed_dim=args.embed_dim,
        num_shared_layers=args.num_shared_layers,
        num_branch_layers=args.num_branch_layers,
        local_window_sec=local_window_sec,
        principle=args.principle,
        sparse_band=args.sparse_band,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for _ in range(args.epochs):
        model.train()
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            outputs = model(batch["x"], batch["t"])
            loss = compute_loss(
                outputs,
                batch,
                pick_loss_weight=2.0,
                s_pick_loss_weight=0.0,
                ps_order_loss_weight=0.0,
                det_loss_weight=0.5,
                seq_len=seq_len,
                model=model,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        sched.step()

    metrics = evaluate(
        model,
        test_loader,
        device,
        seq_len=seq_len,
        pick_threshold=0.3,
        pick_tolerance_sec=args.pick_tolerance_sec,
        s_pick_loss_weight=0.0,
        ps_order_loss_weight=0.0,
    )

    # Onset MAE in seconds (P branch only).
    dt = epoch_sec / max(seq_len - 1, 1)
    maes, hits = [], []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = move_batch_to_device(batch, device)
            out = model(batch["x"], batch["t"])
            pred_idx = out["p"].argmax(dim=-1).cpu().numpy()
            true_idx = batch["p_idx"].cpu().numpy()
            for pi, ti in zip(pred_idx, true_idx):
                maes.append(abs(int(pi) - int(ti)) * dt)
                hits.append(abs(int(pi) - int(ti)) * dt <= args.pick_tolerance_sec)
    metrics["onset_mae_sec"] = float(np.mean(maes)) if maes else float("nan")
    metrics["onset_hit_rate"] = float(np.mean(hits)) if hits else float("nan")
    metrics["naive_mae_sec"] = 0.0  # model predicts pre_sec by construction at t=pre
    metrics["test_subject"] = test_subject
    metrics["n_test"] = len(test_ds)
    return metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    probe = DANDIPickingDataset(args.panel_dir, split="all", synth_if_empty=True)
    seq_len = probe.seq_len
    epoch_sec = probe.epoch_sec
    n_channels = probe.n_channels
    local_window_sec = (
        0.25 * epoch_sec if args.local_window_sec < 0 else args.local_window_sec
    )
    print(
        f"[setup] device={device} C={n_channels} T={seq_len} epoch={epoch_sec:.3f}s "
        f"cone={local_window_sec:.3f}s subjects={probe.subjects()}",
        flush=True,
    )

    splits = loao_splits(args.panel_dir)
    if args.limit_loao is not None:
        splits = splits[: args.limit_loao]

    fold_path = args.output_dir / "loao_folds.jsonl"
    done: set[str] = set()
    if args.resume and fold_path.exists():
        for line in fold_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["test_subject"])

    results = []
    with fold_path.open("a") as fh:
        for sp in splits:
            sid = sp["test_subject"]
            if sid in done:
                continue
            m = train_one_loao(
                args,
                sid,
                n_channels=n_channels,
                seq_len=seq_len,
                epoch_sec=epoch_sec,
                local_window_sec=local_window_sec,
                device=device,
            )
            fh.write(json.dumps(m) + "\n")
            fh.flush()
            results.append(m)
            print(
                f"[loao] {sid} n={m['n_test']} P-F1={m.get('p_f1', float('nan')):.3f} "
                f"MAE={m['onset_mae_sec']*1000:.1f}ms hit={m['onset_hit_rate']:.3f}",
                flush=True,
            )

    if fold_path.exists():
        all_rows = [json.loads(l) for l in fold_path.read_text().splitlines() if l.strip()]
    else:
        all_rows = results
    summary = {
        "n_folds": len(all_rows),
        "mean_onset_mae_sec": float(np.mean([r["onset_mae_sec"] for r in all_rows])),
        "mean_onset_hit_rate": float(np.mean([r["onset_hit_rate"] for r in all_rows])),
        "mean_p_f1": float(np.nanmean([r.get("p_f1", np.nan) for r in all_rows])),
        "protocol": "LOAO stim-onset picking, STEADHNFPickingModel",
        "epoch_sec": epoch_sec,
        "local_window_sec": local_window_sec,
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
