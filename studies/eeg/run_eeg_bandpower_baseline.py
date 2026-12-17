#!/usr/bin/env python
"""Band-power-only baseline for ds004504 (HC/FTD/AD).

Establishes the "shortcut ceiling": how far can a classifier get using nothing
but per-channel log band power? Any propagation-physics model must beat this to
claim it captured something beyond spectral amplitude.

Uses the same subject-level split as studies/eeg/train_eeg_native.py (seed=42,
57/13/18) so numbers are directly comparable, and additionally reports
leave-one-subject-out over all 88 subjects for a lower-variance estimate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hnf.eeg_clinical import FEATURE_BANDS_HZ  # noqa: E402
from hnf.eeg_dataset import CLINICAL_LABEL_TO_ID, EEGDataset  # noqa: E402


def per_channel_log_bandpower(
    x: np.ndarray,
    sample_rate: float,
    bands: tuple[tuple[str, float, float], ...] = FEATURE_BANDS_HZ,
) -> np.ndarray:
    """Log band power per channel for one epoch ``(C, T)`` -> ``(C * n_bands,)``."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected (C,T), got {x.shape}")
    _, t = x.shape
    window = np.hanning(t)
    spec = np.fft.rfft(x * window[None, :], axis=1)
    power = (np.abs(spec) ** 2) / max(float(np.sum(window**2)), 1e-12)
    freqs = np.fft.rfftfreq(t, d=1.0 / float(sample_rate))
    feats = []
    for _, lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            feats.append(np.full(x.shape[0], np.nan))
            continue
        feats.append(np.log10(np.maximum(power[:, mask].sum(axis=1), 1e-20)))
    return np.concatenate(feats, axis=0)


def feature_names(n_channels: int, bands=FEATURE_BANDS_HZ) -> list[str]:
    return [f"bp_{name}_ch{c:02d}" for name, _, _ in bands for c in range(n_channels)]


def collect_subject_features(
    data_dir: Path,
    *,
    sample_rate: int,
    epoch_sec: float,
    stride_sec: float,
    seed: int,
    max_epochs_per_subject: Optional[int],
) -> dict:
    """Per-subject mean feature vector plus label/split/demographics."""
    acc: dict[str, list[np.ndarray]] = defaultdict(list)
    meta: dict[str, dict] = {}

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
        print(f"[{split}] {len(ds.subjects)} subjects, {len(ds)} epochs", flush=True)
        seen: set[str] = set()
        for i in range(len(ds)):
            item = ds[i]
            sid = item["subject_id"]
            if sid not in seen:
                seen.add(sid)
                print(f"  [{split}] {len(seen)}/{len(ds.subjects)} {sid}", flush=True)
            if (
                max_epochs_per_subject is not None
                and len(acc[sid]) >= max_epochs_per_subject
            ):
                continue
            x = item["x"].numpy()
            acc[sid].append(per_channel_log_bandpower(x, sample_rate))
            if sid not in meta:
                meta[sid] = {
                    "split": split,
                    "label": int(item["label"]),
                    "clinical_group": item["clinical_group"],
                    "age": float(item["age"]),
                    "gender": item["gender"],
                }

    subjects = sorted(acc)
    out = {
        "subject_ids": subjects,
        "X": np.stack([np.mean(np.stack(acc[s], 0), 0) for s in subjects], 0),
        "y": np.array([meta[s]["label"] for s in subjects], dtype=np.int64),
        "split": np.array([meta[s]["split"] for s in subjects]),
        "age": np.array([meta[s]["age"] for s in subjects], dtype=np.float64),
        "group": np.array([meta[s]["clinical_group"] for s in subjects]),
        "n_epochs": np.array([len(acc[s]) for s in subjects], dtype=np.int64),
    }
    return out


def _macro_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """One-vs-rest macro AUC via rank statistic; nan if a class is absent."""
    classes = np.unique(y_true)
    aucs = []
    for k in range(probs.shape[1]):
        if k not in classes:
            continue
        pos = y_true == k
        if pos.all() or not pos.any():
            continue
        order = np.argsort(probs[:, k])
        ranks = np.empty(len(order), dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1)
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        aucs.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else float("nan")


def evaluate(X, y, train_idx, test_idx, *, n_classes: int, seed: int, C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, C=C, random_state=seed),
    )
    clf.fit(X[train_idx], y[train_idx])
    probs = clf.predict_proba(X[test_idx])
    full = np.zeros((len(test_idx), n_classes))
    for j, k in enumerate(clf.classes_):
        full[:, int(k)] = probs[:, j]
    pred = full.argmax(axis=1)
    return pred, full


def run_task(data: dict, *, task: str, seed: int, C: float) -> dict:
    """task='3class' | 'binary' (patient vs HC) | 'ad_vs_ftd'."""
    X, y_raw, split = data["X"], data["y"], data["split"]
    keep = np.ones(len(y_raw), dtype=bool)

    if task == "3class":
        y, n_classes = y_raw.copy(), 3
    elif task == "binary":
        y, n_classes = (y_raw > 0).astype(np.int64), 2
    elif task == "ad_vs_ftd":
        keep = y_raw > 0
        y, n_classes = (y_raw == 2).astype(np.int64), 2
    else:
        raise ValueError(task)

    Xf, yf, sf = X[keep], y[keep], split[keep]

    tr = np.where(np.isin(sf, ["train", "val"]))[0]
    te = np.where(sf == "test")[0]
    pred, probs = evaluate(Xf, yf, tr, te, n_classes=n_classes, seed=seed, C=C)
    holdout = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "subject_acc": float((pred == yf[te]).mean()),
        "macro_auc": _macro_auc(yf[te], probs),
        "confusion": _confusion(yf[te], pred, n_classes).tolist(),
    }

    # Leave-one-subject-out over all subjects: lower variance than n=18 test.
    loso_pred = np.zeros(len(yf), dtype=np.int64)
    loso_probs = np.zeros((len(yf), n_classes))
    for i in range(len(yf)):
        tr_i = np.delete(np.arange(len(yf)), i)
        p, pr = evaluate(Xf, yf, tr_i, np.array([i]), n_classes=n_classes, seed=seed, C=C)
        loso_pred[i], loso_probs[i] = p[0], pr[0]
    loso = {
        "n": int(len(yf)),
        "subject_acc": float((loso_pred == yf).mean()),
        "macro_auc": _macro_auc(yf, loso_probs),
        "confusion": _confusion(yf, loso_pred, n_classes).tolist(),
        "majority_baseline": float(np.bincount(yf).max() / len(yf)),
    }
    return {"task": task, "holdout_test": holdout, "loso": loso}


def _confusion(y_true, y_pred, n_classes) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    for a, b in zip(y_true, y_pred):
        m[int(a), int(b)] += 1
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("external_data/eeg_adftd"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eeg/bandpower_baseline"))
    ap.add_argument("--sample-rate", type=int, default=128)
    ap.add_argument("--epoch-sec", type=float, default=10.0)
    ap.add_argument("--stride-sec", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=0.1, help="Inverse L2 strength")
    ap.add_argument("--max-epochs-per-subject", type=int, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = collect_subject_features(
        args.data_dir,
        sample_rate=args.sample_rate,
        epoch_sec=args.epoch_sec,
        stride_sec=args.stride_sec,
        seed=args.seed,
        max_epochs_per_subject=args.max_epochs_per_subject,
    )
    print(
        f"subjects={len(data['subject_ids'])} feat_dim={data['X'].shape[1]} "
        f"groups={dict(zip(*np.unique(data['group'], return_counts=True)))}"
    )

    results = {
        "config": {
            "sample_rate": args.sample_rate,
            "epoch_sec": args.epoch_sec,
            "stride_sec": args.stride_sec,
            "seed": args.seed,
            "C": args.C,
            "feature": "per-channel log band power (19ch x 4 bands)",
            "feat_dim": int(data["X"].shape[1]),
            "n_subjects": int(len(data["subject_ids"])),
        },
        "tasks": [run_task(data, task=t, seed=args.seed, C=args.C)
                  for t in ("binary", "3class", "ad_vs_ftd")],
    }

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(
        args.out_dir / "subject_features.npz",
        X=data["X"], y=data["y"], split=data["split"],
        subject_ids=np.array(data["subject_ids"]), age=data["age"], group=data["group"],
        feature_names=np.array(feature_names(data["X"].shape[1] // len(FEATURE_BANDS_HZ))),
    )

    lines = ["# Band-power-only baseline (ds004504)", "",
             f"Per-channel log band power, {data['X'].shape[1]} features, "
             f"{len(data['subject_ids'])} subjects.", "",
             "| task | holdout acc (n=18) | holdout AUC | LOSO acc | LOSO AUC | majority |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in results["tasks"]:
        h, l = r["holdout_test"], r["loso"]
        lines.append(
            f"| {r['task']} | {h['subject_acc']:.3f} | {h['macro_auc']:.3f} | "
            f"{l['subject_acc']:.3f} | {l['macro_auc']:.3f} | {l['majority_baseline']:.3f} |"
        )
    (args.out_dir / "BASELINE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
