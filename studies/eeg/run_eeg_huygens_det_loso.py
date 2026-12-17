#!/usr/bin/env python
"""Leave-one-subject-out evaluation of the EEG Huygens detection model.

Trains one 3-class (HC/FTD/AD) model per fold and derives all three tasks from
its logits, so 88 folds cost 88 trainings rather than 264:

    binary      P(FTD) + P(AD)  vs  P(HC)
    ad_vs_ftd   P(AD) vs P(FTD), restricted to true patients
    3class      argmax

Results are appended to ``folds.jsonl`` after every fold, so an interrupted run
can be resumed with ``--resume``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hnf.eeg_dataset import EEGDataset  # noqa: E402
from hnf.eeg_huygens_det import EEGHuygensDetModel, build_time_axis  # noqa: E402


def build_cache(
    data_dir: Path,
    cache_path: Path,
    *,
    sample_rate: int,
    epoch_sec: float,
    stride_sec: float,
    seed: int,
    max_epochs_per_subject: int | None,
) -> dict:
    """Materialize every epoch of all 88 subjects once into an npz."""
    if cache_path.exists():
        print(f"[cache] reusing {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        return {k: z[k] for k in z.files}

    xs: list[np.ndarray] = []
    sids: list[str] = []
    labels: list[int] = []
    per_subject: dict[str, int] = defaultdict(int)

    for split in ("train", "val", "test"):
        ds = EEGDataset(
            data_dir,
            split=split,
            seed=seed,
            sample_rate=sample_rate,
            epoch_sec=epoch_sec,
            stride_sec=stride_sec,
            synthetic_if_missing=False,
        )
        print(f"[cache] {split}: {len(ds.subjects)} subjects, {len(ds)} epochs", flush=True)
        for i in range(len(ds)):
            item = ds[i]
            sid = item["subject_id"]
            if max_epochs_per_subject is not None and per_subject[sid] >= max_epochs_per_subject:
                continue
            per_subject[sid] += 1
            xs.append(item["x"].numpy().astype(np.float32))
            sids.append(sid)
            labels.append(int(item["label"]))

    out = {
        "X": np.stack(xs, 0),
        "subject": np.array(sids),
        "y": np.array(labels, dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    print(f"[cache] wrote {cache_path} X={out['X'].shape}", flush=True)
    return out


def train_one_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    args,
    device: torch.device,
) -> np.ndarray:
    """Train on ``train_mask`` epochs, return softmax probs for ``test_mask``."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = EEGHuygensDetModel(
        n_channels=X.shape[1],
        n_classes=3,
        embed_dim=args.embed_dim,
        num_shared_layers=args.num_layers,
        spatial_mode=args.spatial_mode,
        epoch_sec=args.epoch_sec,
        local_window_sec=args.local_window_sec,
        dropout=args.dropout,
        principle=args.principle,
        residual_energy=args.residual_energy,
    ).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(X[train_mask]), torch.from_numpy(y[train_mask])
    )
    loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, num_workers=0
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Class weights: FTD is the minority group (23 vs 36 AD vs 29 HC).
    counts = np.bincount(y[train_mask], minlength=3).astype(np.float64)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) / 3.0, dtype=torch.float32).to(device)

    t_axis = build_time_axis(X.shape[2], args.epoch_sec, device=device)

    model.train()
    for ep in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        for step, (xb, yb) in enumerate(loader):
            xb, yb = xb.to(device), yb.to(device)
            t = t_axis.unsqueeze(0).expand(xb.size(0), -1, -1)
            loss = F.cross_entropy(model(xb, t)["logits"], yb, weight=w)
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()

    model.eval()
    probs = []
    with torch.no_grad():
        te = torch.from_numpy(X[test_mask])
        for i in range(0, len(te), args.eval_batch_size):
            xb = te[i : i + args.eval_batch_size].to(device)
            t = t_axis.unsqueeze(0).expand(xb.size(0), -1, -1)
            probs.append(torch.softmax(model(xb, t)["logits"], dim=-1).cpu().numpy())
    return np.concatenate(probs, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("external_data/eeg_adftd"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eeg/huygens_det_loso"))
    ap.add_argument("--cache", type=Path, default=Path("outputs/eeg/epoch_cache_s10_c40.npz"))
    ap.add_argument("--spatial-mode", choices=["trace", "perchan"], default="trace")
    ap.add_argument("--sample-rate", type=int, default=128)
    ap.add_argument("--epoch-sec", type=float, default=10.0)
    ap.add_argument("--stride-sec", type=float, default=10.0)
    ap.add_argument("--max-epochs-per-subject", type=int, default=40)
    ap.add_argument("--local-window-sec", type=float, default=2.5)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--principle", default="huygens")
    ap.add_argument("--residual-energy", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit-folds", type=int, default=None, help="Debug: run first N folds")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--no-shuffle-folds",
        action="store_true",
        help="Process subjects in ID order. ds004504 IDs are blocked by group "
        "(AD 1-36, HC 37-65, FTD 66-88), so the default shuffles instead, "
        "keeping partial results class-balanced and interpretable.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"[setup] device={device} spatial_mode={args.spatial_mode}", flush=True)

    cache = build_cache(
        args.data_dir,
        args.cache,
        sample_rate=args.sample_rate,
        epoch_sec=args.epoch_sec,
        stride_sec=args.stride_sec,
        seed=args.seed,
        max_epochs_per_subject=args.max_epochs_per_subject,
    )
    X, y, subject = cache["X"], cache["y"], cache["subject"]
    subjects = sorted(set(subject.tolist()))
    print(f"[data] {X.shape[0]} epochs, {len(subjects)} subjects, X={X.shape}", flush=True)

    m = EEGHuygensDetModel(
        n_channels=X.shape[1], spatial_mode=args.spatial_mode,
        epoch_sec=args.epoch_sec, local_window_sec=args.local_window_sec,
    )
    print(
        f"[model] params={sum(p.numel() for p in m.parameters())} "
        f"light_cone={m.light_cone_bins(X.shape[2])} bins of {X.shape[2]}",
        flush=True,
    )
    del m

    fold_path = args.out_dir / "folds.jsonl"
    done: set[str] = set()
    if args.resume and fold_path.exists():
        for line in fold_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["subject"])
        print(f"[resume] {len(done)} folds already done", flush=True)

    todo = [s for s in subjects if s not in done]
    if not args.no_shuffle_folds:
        np.random.default_rng(args.seed).shuffle(todo)
    if args.limit_folds is not None:
        todo = todo[: args.limit_folds]
    label_of = {s: int(y[subject == s][0]) for s in subjects}
    print(
        "[order] first 12 folds: "
        + " ".join(f"{s}({label_of[s]})" for s in todo[:12]),
        flush=True,
    )

    t_start = time.time()
    with fold_path.open("a") as fh:
        for k, sid in enumerate(todo):
            test_mask = subject == sid
            train_mask = ~test_mask
            t0 = time.time()
            probs = train_one_fold(
                X, y, train_mask, test_mask, args=args, device=device
            )
            elapsed = time.time() - t0
            rec = {
                "subject": sid,
                "label": int(y[test_mask][0]),
                "n_epochs": int(test_mask.sum()),
                "mean_probs": probs.mean(axis=0).tolist(),
                "epoch_probs": probs.tolist(),
                "seconds": round(elapsed, 1),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            eta = (time.time() - t_start) / (k + 1) * (len(todo) - k - 1) / 3600
            print(
                f"[fold {k+1}/{len(todo)}] {sid} label={rec['label']} "
                f"pred={int(np.argmax(rec['mean_probs']))} {elapsed:.0f}s ETA={eta:.1f}h",
                flush=True,
            )

    print(f"[done] total {(time.time()-t_start)/3600:.2f}h -> {fold_path}", flush=True)


if __name__ == "__main__":
    main()
