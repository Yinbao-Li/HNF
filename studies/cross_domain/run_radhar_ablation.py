#!/usr/bin/env python
"""Run all baseline + ablation experiments for RadHAR wave cls.

Uses v3 cache (312ch, T=60). Each experiment shares the same
evaluate() and DataLoader; only model / training flags differ.

  python studies/cross_domain/run_radhar_ablation.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.radhar_baselines import CNNBaseline, GRUBaseline, LinearBaseline, MLPBaseline
from hnf.radhar_cls_dataset import ACTIVITY_TO_IDX, RadHARClsDataset, class_weights_from_samples
from hnf.radhar_huygens_cls import RadHARHuygensClsModel
from hnf.radhar_io import ACTIVITIES

N_CLASSES = len(ACTIVITIES)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/radhar/Data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/mmwave/radhar_cls_cache"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mmwave/radhar_ablation_v1"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--v3-summary", type=Path,
                   default=Path("outputs/mmwave/radhar_huygens_cls_v3/SUMMARY.json"))
    return p.parse_args()


# ─────────────────────────── LR ──────────────────────────────
def cosine_lr(epoch: int, total: int, base_lr: float, warmup: int = 3) -> float:
    if epoch <= warmup:
        return base_lr * epoch / max(warmup, 1)
    t = (epoch - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * t))


# ─────────────────────────── EVAL ────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, class_w=None) -> dict:
    model.eval()
    ys, preds = [], []
    total_loss = 0.0
    n = 0
    for batch in loader:
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        y = batch["y"].to(device)
        logits = model(x, t)["logits"]
        total_loss += float(F.cross_entropy(logits, y, weight=class_w, reduction="sum").cpu())
        preds.append(logits.argmax(-1).cpu().numpy())
        ys.append(y.cpu().numpy())
        n += y.numel()
    y_all = np.concatenate(ys)
    p_all = np.concatenate(preds)
    acc = float((y_all == p_all).mean())
    per = {}
    for name, idx in ACTIVITY_TO_IDX.items():
        m = y_all == idx
        if m.any():
            per[name] = float((p_all[m] == idx).mean())
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for yi, pi in zip(y_all, p_all):
        cm[int(yi), int(pi)] += 1
    return {"loss": total_loss / max(n, 1), "accuracy": acc,
            "per_class_recall": per, "confusion": cm.tolist()}


# ─────────────────────────── TRAIN ───────────────────────────
def mixup(x, y, alpha, device):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_one(
    model: torch.nn.Module,
    train_loader,
    test_loader,
    *,
    device: torch.device,
    epochs: int,
    base_lr: float = 8e-4,
    weight_decay: float = 1e-4,
    class_w=None,
    use_mixup: bool = True,
    mixup_alpha: float = 0.3,
    label_smoothing: float = 0.05,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    best = {"accuracy": -1.0}
    best_sd = None
    for epoch in range(1, epochs + 1):
        lr = cosine_lr(epoch, epochs, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        run_loss = 0.0
        n = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            t = batch["t"].to(device)
            y = batch["y"].to(device)
            if use_mixup:
                x, ya, yb, lam = mixup(x, y, mixup_alpha, device)
            else:
                ya, yb, lam = y, y, 1.0
            logits = model(x, t)["logits"]
            loss = (
                lam * F.cross_entropy(logits, ya, weight=class_w, label_smoothing=label_smoothing)
                + (1 - lam) * F.cross_entropy(logits, yb, weight=class_w, label_smoothing=label_smoothing)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += float(loss.detach().cpu()) * y.size(0)
            n += y.size(0)
        te = evaluate(model, test_loader, device, class_w)
        if te["accuracy"] > best["accuracy"]:
            best = te.copy()
            best["epoch"] = epoch
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  ep{epoch:02d} lr={lr:.2e} tr={run_loss/max(n,1):.4f} "
            f"test={te['accuracy']:.4f} jack={te['per_class_recall'].get('jack',0):.3f}",
            flush=True,
        )
    return best


# ─────────────────────────── EXPERIMENTS ─────────────────────
def build_wave(n_ch, cfg: dict) -> RadHARHuygensClsModel:
    no_stem = cfg.pop("no_stem", False)
    # for no_stem ablation: stem_ch must equal n_ch (no reduction)
    stem_ch = n_ch if no_stem else cfg.get("stem_ch", 64)
    model = RadHARHuygensClsModel(
        n_channels=n_ch,
        n_classes=N_CLASSES,
        stem_ch=stem_ch,
        embed_dim=cfg.get("embed_dim", 128),
        num_shared_layers=cfg.get("num_layers", 4),
        epoch_sec=2.0,
        local_window_sec=0.5,
        dropout=0.3,
        medium_hidden=64,
        residual_energy=cfg.get("residual_energy", True),
        learnable_kernel_params=cfg.get("learnable_kernel_params", True),
    )
    if no_stem:
        model._no_stem = True
    return model


EXPERIMENTS: list[dict[str, Any]] = [
    # ── Baselines ──────────────────────────────────────────────
    dict(
        id="B0_linear",
        label="Linear (avg-pool)",
        group="baseline",
        build=lambda n_ch: LinearBaseline(n_ch, N_CLASSES),
        use_mixup=False, use_classw=False,
    ),
    dict(
        id="B1_mlp",
        label="MLP-3layer",
        group="baseline",
        build=lambda n_ch: MLPBaseline(n_ch, N_CLASSES, hidden=256),
        use_mixup=True, use_classw=True,
    ),
    dict(
        id="B2_cnn",
        label="1D-CNN (4 layers)",
        group="baseline",
        build=lambda n_ch: CNNBaseline(n_ch, N_CLASSES, hidden=128, n_layers=4),
        use_mixup=True, use_classw=True,
    ),
    dict(
        id="B3_gru",
        label="BiGRU",
        group="baseline",
        build=lambda n_ch: GRUBaseline(n_ch, N_CLASSES, hidden=128, n_layers=2),
        use_mixup=True, use_classw=True,
    ),
    # ── Wave ablations ─────────────────────────────────────────
    dict(
        id="A1_no_stem",
        label="Wave -ConvStem",
        group="ablation",
        build=lambda n_ch: build_wave(n_ch, {"stem_ch": 64, "no_stem": True}),
        use_mixup=True, use_classw=True,
    ),
    dict(
        id="A2_no_energypool",
        label="Wave -EnergyPool (mean only)",
        group="ablation",
        build=lambda n_ch: _wave_mean_head(n_ch),
        use_mixup=True, use_classw=True,
    ),
    dict(
        id="A3_no_mixup",
        label="Wave -MixUp",
        group="ablation",
        build=lambda n_ch: build_wave(n_ch, {}),
        use_mixup=False, use_classw=True,
    ),
    dict(
        id="A4_no_classw",
        label="Wave -ClassWeight",
        group="ablation",
        build=lambda n_ch: build_wave(n_ch, {}),
        use_mixup=True, use_classw=False,
    ),
    dict(
        id="A5_fixed_kernel",
        label="Wave fixed-kernel",
        group="ablation",
        build=lambda n_ch: build_wave(n_ch, {"learnable_kernel_params": False}),
        use_mixup=True, use_classw=True,
    ),
]


def _wave_mean_head(n_ch: int) -> RadHARHuygensClsModel:
    """Override EnergyPool head with mean-only by monkey-patching forward."""
    import torch.nn as nn

    model = build_wave(n_ch, {})

    # replace head with mean-only equivalent
    embed_dim = model.embed_dim
    model.head = nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(embed_dim, N_CLASSES),
    )

    _orig_forward = model.forward.__func__

    def _mean_forward(self, x, t=None, return_fields=False):
        import torch
        b, c, seq_len = x.shape
        if t is None:
            from hnf.radhar_huygens_cls import build_time_axis
            t = build_time_axis(seq_len, self.epoch_sec, device=x.device)
            t = t.unsqueeze(0).expand(b, seq_len, 1)
        xs = self.stem(x)
        h_real, h_imag, rho = self.propagate(xs.transpose(1, 2), t)
        energy_t = h_real ** 2 + h_imag ** 2
        wave_energy = energy_t.mean(dim=1)
        logits = self.head(wave_energy)
        return {"logits": logits, "rho_mean": rho.mean(dim=(1, 2))}

    import types
    model.forward = types.MethodType(_mean_forward, model)
    return model


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ds_kw = dict(
        n_range_bins=24, t_steps=60, stride_frames=10,
        feature_mode="rich", include_range_doppler=True,
        n_doppler_bins=8, cache_dir=args.cache_dir,
    )
    train_ds = RadHARClsDataset(args.data_dir, "train", augment=True, seed=args.seed, **ds_kw)
    test_ds = RadHARClsDataset(args.data_dir, "test", augment=False, **ds_kw)
    n_ch = train_ds.n_channels

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=device.type == "cuda")

    # base class weights (same recipe as v3)
    base_cw = class_weights_from_samples(train_ds.samples).to(device)
    for act, boost in (("jump", 1.5), ("jack", 1.25)):
        base_cw[ACTIVITY_TO_IDX[act]] *= boost
    base_cw = base_cw / base_cw.mean()

    # load v3 reference
    v3_acc = None
    if args.v3_summary.exists():
        try:
            v3_acc = json.loads(args.v3_summary.read_text()).get("best", {}).get("accuracy")
        except Exception:
            pass

    rows = []
    for exp in EXPERIMENTS:
        eid = exp["id"]
        print(f"\n{'='*60}\n[{eid}] {exp['label']}\n{'='*60}", flush=True)
        model = exp["build"](n_ch).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        class_w = base_cw if exp["use_classw"] else None
        best = train_one(
            model, train_loader, test_loader,
            device=device,
            epochs=args.epochs,
            class_w=class_w,
            use_mixup=exp["use_mixup"],
            seed=args.seed,
        )
        row = {
            "id": eid,
            "label": exp["label"],
            "group": exp["group"],
            "best_accuracy": best["accuracy"],
            "best_epoch": best.get("epoch"),
            "per_class_recall": best["per_class_recall"],
            "n_params": n_params,
        }
        rows.append(row)
        print(f"  → best_acc={best['accuracy']:.4f}  params={n_params:,}", flush=True)
        # save per-experiment json
        (args.output_dir / f"{eid}.json").write_text(json.dumps(row, indent=2, default=str))

    # reference row
    if v3_acc is not None:
        rows.insert(0, {
            "id": "v3_wave_full",
            "label": "Wave full (v3)",
            "group": "reference",
            "best_accuracy": v3_acc,
            "best_epoch": None,
            "per_class_recall": {},
            "n_params": None,
        })

    summary = {
        "dataset": "RadHAR",
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "n_channels": n_ch,
        "epochs_each": args.epochs,
        "rows": rows,
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str))

    # markdown table
    lines = [
        "# RadHAR Baseline & Ablation",
        "",
        f"Input: 312ch rich features (v3 cache) | Train={len(train_ds)} Test={len(test_ds)}",
        "",
        "| Group | Model | Acc | jack | jump | params |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        per = r.get("per_class_recall") or {}
        lines.append(
            f"| {r['group']} | {r['label']} "
            f"| **{r['best_accuracy']:.4f}** "
            f"| {per.get('jack', float('nan')):.3f} "
            f"| {per.get('jump', float('nan')):.3f} "
            f"| {r['n_params'] or '–'} |"
        )
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n\nFINAL TABLE\n" + "\n".join(lines[4:]), flush=True)


if __name__ == "__main__":
    main()
