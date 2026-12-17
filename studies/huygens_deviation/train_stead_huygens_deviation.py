# -*- coding: utf-8 -*-
"""Train / ablate Huygens Propagation Deviation Operator on STEAD events.

Priority: interpretable α (stability, path consistency, counterfactuals),
not leaderboard forecast MSE.

Example:
  PYTHONPATH=. python studies/huygens_deviation/train_stead_huygens_deviation.py \\
    --mode huygens_alpha --max-events 64 --epochs 5 \\
    --output-dir outputs/huygens_deviation/smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eval_phys import evaluate_batch
from hnf.huygens_deviation.losses import LossWeights, total_loss
from hnf.huygens_deviation.model import AblationMode, build_operator
from hnf.huygens_deviation.stead_event_dataset import (
    STEADMultiStationEventDataset,
    collate_pad_events,
)
from hnf.huygens_deviation.visualize import (
    save_alpha_heatmap,
    save_alpha_npz,
    save_rollout_panel,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        type=str,
        default=AblationMode.HUYGENS_ALPHA.value,
        choices=[m.value for m in AblationMode],
    )
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--max-stations", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=120)
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--max-val-events", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", type=str, default="outputs/huygens_deviation/stead")
    p.add_argument(
        "--alpha-mode",
        type=str,
        default="static",
        choices=["ones", "static", "dynamic", "residual"],
    )
    p.add_argument("--residual-scale", type=float, default=1.0)
    p.add_argument("--wave-speed", type=float, default=6.0)
    p.add_argument("--gamma", type=float, default=1e-4)
    p.add_argument("--learnable-prior", action="store_true")
    p.add_argument("--context-frac", type=float, default=0.5)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def run_eval(model, loader, device, save_dir: Path | None = None, max_save: int = 8):
    model.eval()
    metrics_acc: list[dict] = []
    n_saved = 0
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(
            batch["x"],
            batch["dist_ij_km"],
            batch["dist_src_km"],
            batch["dt_sec"],
            batch["station_mask"],
            batch.get("xy_km"),
        )
        metrics_acc.append(evaluate_batch(out, batch, model=model))
        if save_dir is not None and n_saved < max_save:
            b = batch["x"].size(0)
            for i in range(b):
                if n_saved >= max_save:
                    break
                n = int(batch["station_mask"][i].sum().item())
                sid = batch["source_id"][i]
                names = batch["station_names"][i][:n]
                alpha_i = out["alpha"][i, :n, :n].detach().cpu()
                save_alpha_npz(
                    save_dir / "alpha" / f"{sid}.npz",
                    alpha_i,
                    sid,
                    meta={
                        "dist_ij_km": batch["dist_ij_km"][i, :n, :n].cpu().numpy(),
                        "station_names": names,
                        "p_rel_sec": batch["p_rel_sec"][i, :n].cpu().numpy(),
                        "dist_src_km": batch["dist_src_km"][i, :n].cpu().numpy(),
                    },
                )
                save_alpha_heatmap(
                    save_dir / "fig" / f"alpha_{sid}.png",
                    alpha_i,
                    batch["dist_ij_km"][i, :n, :n],
                    names,
                    sid,
                )
                save_rollout_panel(
                    save_dir / "fig" / f"rollout_{sid}.png",
                    batch["x"][i, :n],
                    out["pred_next"][i, :n],
                    names,
                    sid,
                )
                n_saved += 1
    if not metrics_acc:
        return {}
    keys = metrics_acc[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics_acc if k in m and np.isfinite(m[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "alpha").mkdir(exist_ok=True)
    (out_dir / "fig").mkdir(exist_ok=True)
    device = torch.device(args.device)

    train_ds = STEADMultiStationEventDataset(
        "train",
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        max_events=args.max_events,
        seed=args.seed,
    )
    val_ds = STEADMultiStationEventDataset(
        "val",
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        max_events=args.max_val_events,
        seed=args.seed,
    )
    if len(train_ds) == 0:
        raise RuntimeError(
            "No multi-station STEAD train events found. Check STEAD path / min_stations."
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_pad_events,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_pad_events,
        num_workers=args.num_workers,
    )

    model = build_operator(
        args.mode,
        gamma=args.gamma,
        wave_speed_km_s=args.wave_speed,
        learnable_prior=args.learnable_prior,
        alpha_mode="ones" if args.mode == "fixed_kh" else args.alpha_mode,
        residual_scale=args.residual_scale,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    weights = LossWeights()
    if args.mode != "huygens_alpha":
        # Baselines: no α regularizers (α is dummy ones / unused)
        weights = LossWeights(
            pred=1.0,
            alpha_tv_time=0.0,
            alpha_tv_space=0.0,
            alpha_sparse=0.0,
            alpha_prior=0.0,
        )

    history = []
    best_val = float("inf")
    print(
        f"[HDev] mode={args.mode} train={len(train_ds)} val={len(val_ds)} device={device}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model(
                batch["x"],
                batch["dist_ij_km"],
                batch["dist_src_km"],
                batch["dt_sec"],
                batch["station_mask"],
                batch.get("xy_km"),
            )
            loss, stats = total_loss(
                out["pred_next"],
                out["target_next"],
                out["alpha"],
                batch["station_mask"],
                weights,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(stats)

        train_mse = float(np.mean([s["pred_mse"] for s in losses])) if losses else float("nan")
        val_metrics = run_eval(
            model,
            val_loader,
            device,
            save_dir=out_dir if (epoch % args.save_every == 0) else None,
        )
        row = {
            "epoch": epoch,
            "train_pred_mse": train_mse,
            "sec": time.time() - t0,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(
            f"[HDev] epoch={epoch} train_mse={train_mse:.5f} "
            f"val_mse={val_metrics.get('pred_mse', float('nan')):.5f} "
            f"fwd_bias={val_metrics.get('forward_bias', float('nan')):.3f} "
            f"a_dev={val_metrics.get('alpha_dev_mean', float('nan')):.3f} "
            f"cf_drop={val_metrics.get('cf_energy_drop_frac', float('nan')):.2f} "
            f"({row['sec']:.1f}s)",
            flush=True,
        )
        ckpt = {
            "epoch": epoch,
            "args": vars(args),
            "model": model.state_dict(),
            "val": val_metrics,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_metrics.get("pred_mse", float("inf")) < best_val:
            best_val = val_metrics["pred_mse"]
            torch.save(ckpt, out_dir / "best.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(
            "# STEAD Huygens Deviation run\n\n"
            f"- mode: `{args.mode}`\n"
            f"- train events: {len(train_ds)}\n"
            f"- val events: {len(val_ds)}\n"
            "- Primary artifacts: `alpha/*.npz` (per-event α), `fig/`, `best.pt`\n"
            "- Success criterion: α stable / path-consistent / counterfactual-sensible — not SOTA MSE.\n"
        )
    print(f"[HDev] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
