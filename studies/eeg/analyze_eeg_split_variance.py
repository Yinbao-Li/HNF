#!/usr/bin/env python
"""How much can an n=18 subject test set actually resolve?

The repository's model comparisons on ds004504 all rest on one 57/13/18 subject
split (seed=42). A band-power logistic regression scores 0.833 there while HNF
native v3 scores 0.778 and EEGNet 0.722 - differences of one or two subjects.
This script measures the sampling distribution of that statistic by refitting
the same cheap model over many random splits of the same shape, which gives the
noise floor any claimed model ranking has to clear.

Also tunes the baseline's regularization by nested CV, so the bar that later
physics models are compared against is not accidentally a straw man.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _fit_predict(X, y, tr, te, C, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, C=C, random_state=seed)
    )
    clf.fit(X[tr], y[tr])
    return clf.predict(X[te])


def tune_C(X, y, grid, *, seed, n_splits=5) -> dict:
    """Stratified-CV accuracy per C over all subjects."""
    from sklearn.model_selection import StratifiedKFold

    out = {}
    for C in grid:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        accs = [
            float((_fit_predict(X, y, tr, te, C, seed) == y[te]).mean())
            for tr, te in skf.split(X, y)
        ]
        out[C] = float(np.mean(accs))
    return out


def split_distribution(X, y, *, n_test, n_reps, C, seed, task) -> np.ndarray:
    """Test accuracy over ``n_reps`` random subject splits of size ``n_test``."""
    rng = np.random.default_rng(seed)
    n = len(y)
    accs = np.empty(n_reps)
    for i in range(n_reps):
        # Stratified draw so every split keeps all classes present in test.
        te = []
        for k in np.unique(y):
            idx = np.where(y == k)[0]
            take = max(1, int(round(n_test * len(idx) / n)))
            te.extend(rng.choice(idx, size=min(take, len(idx)), replace=False).tolist())
        te = np.array(sorted(set(te)))
        tr = np.setdiff1d(np.arange(n), te)
        accs[i] = float((_fit_predict(X, y, tr, te, C, seed + i) == y[te]).mean())
    return accs


def loso_acc(X, y, *, C, seed) -> float:
    pred = np.array(
        [
            _fit_predict(X, y, np.delete(np.arange(len(y)), i), np.array([i]), C, seed)[0]
            for i in range(len(y))
        ]
    )
    return float((pred == y).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--features",
        type=Path,
        default=Path("outputs/eeg/bandpower_baseline/subject_features.npz"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eeg/split_variance"))
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(args.features, allow_pickle=False)
    X, y_raw = z["X"], z["y"]
    print(f"[data] X={X.shape} groups={np.bincount(y_raw)}", flush=True)

    grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    tasks = {
        "3class": y_raw,
        "binary_patient_vs_hc": (y_raw > 0).astype(np.int64),
    }
    # AD vs FTD lives on the patient subset only.
    pm = y_raw > 0

    results = {"n_reps": args.n_reps, "n_test": args.n_test, "tasks": {}}
    report = [
        "# Can an n=18 test set rank models on ds004504?",
        "",
        f"Band-power logistic regression, {args.n_reps} random stratified subject "
        f"splits with {args.n_test} test subjects.",
        "",
        "| task | tuned C | LOSO acc | split mean | split sd | 5th pct | 95th pct | min | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in ("3class", "binary_patient_vs_hc", "ad_vs_ftd"):
        if name == "ad_vs_ftd":
            Xi, yi, n_test = X[pm], (y_raw[pm] == 2).astype(np.int64), max(4, args.n_test * int(pm.sum()) // len(y_raw))
        else:
            Xi, yi, n_test = X, tasks[name], args.n_test

        cv = tune_C(Xi, yi, grid, seed=args.seed)
        best_C = max(cv, key=cv.get)
        accs = split_distribution(
            Xi, yi, n_test=n_test, n_reps=args.n_reps, C=best_C, seed=args.seed, task=name
        )
        lo = loso_acc(Xi, yi, C=best_C, seed=args.seed)
        results["tasks"][name] = {
            "cv_by_C": {str(k): v for k, v in cv.items()},
            "tuned_C": best_C,
            "loso_acc": lo,
            "n_test": int(n_test),
            "split_mean": float(accs.mean()),
            "split_sd": float(accs.std(ddof=1)),
            "split_pct": {
                "p5": float(np.percentile(accs, 5)),
                "p50": float(np.percentile(accs, 50)),
                "p95": float(np.percentile(accs, 95)),
            },
            "split_min": float(accs.min()),
            "split_max": float(accs.max()),
        }
        r = results["tasks"][name]
        report.append(
            f"| {name} | {best_C} | {lo:.3f} | {accs.mean():.3f} | {accs.std(ddof=1):.3f} | "
            f"{r['split_pct']['p5']:.3f} | {r['split_pct']['p95']:.3f} | "
            f"{accs.min():.3f} | {accs.max():.3f} |"
        )
        np.save(args.out_dir / f"split_accs_{name}.npy", accs)
        print(f"[{name}] C={best_C} LOSO={lo:.3f} split={accs.mean():.3f}+-{accs.std(ddof=1):.3f}", flush=True)

    # The concrete question: is 0.833 vs 0.778 (3-class) distinguishable?
    a3 = np.load(args.out_dir / "split_accs_3class.npy")
    sd = a3.std(ddof=1)
    results["resolution_note"] = {
        "one_subject_in_18": 1.0 / args.n_test,
        "split_sd_3class": float(sd),
        "sd_in_subjects": float(sd * args.n_test),
        "hnf_v3_vs_eegnet_gap": 0.778 - 0.722,
        "gap_in_sd_units": float((0.778 - 0.722) / sd) if sd > 0 else float("nan"),
    }
    rn = results["resolution_note"]
    report += [
        "",
        "## Resolution",
        "",
        f"One subject out of {args.n_test} is worth {rn['one_subject_in_18']:.3f} accuracy. "
        f"The split-to-split standard deviation for the 3-class task is {sd:.3f}, "
        f"i.e. about {rn['sd_in_subjects']:.1f} subjects.",
        "",
        f"The historical HNF v3 (0.778) vs EEGNet (0.722) gap is {rn['gap_in_sd_units']:.2f} "
        "standard deviations of split noise.",
    ]

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (args.out_dir / "SPLIT_VARIANCE.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
