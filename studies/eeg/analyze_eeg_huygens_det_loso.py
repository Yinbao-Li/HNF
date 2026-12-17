#!/usr/bin/env python
"""Score LOSO folds of the EEG Huygens detection model and test for shortcut use.

Derives all three tasks from the per-fold 3-class probabilities, compares each
against the band-power baseline, and asks the decisive question: once per-subject
log band power is in the model, does the Huygens output still add anything?

The incremental test is a likelihood-ratio test between
    band power  ->  label
    band power + Huygens log-odds  ->  label
fit on the LOSO predictions (which are already out-of-fold for the Huygens side).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_folds(path: Path) -> dict:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    by_sid = {r["subject"]: r for r in recs}  # later folds win if rerun
    sids = sorted(by_sid)
    return {
        "subject_ids": sids,
        "probs": np.array([by_sid[s]["mean_probs"] for s in sids], dtype=np.float64),
        "y": np.array([by_sid[s]["label"] for s in sids], dtype=np.int64),
        "seconds": np.array([by_sid[s].get("seconds", np.nan) for s in sids]),
    }


def auc(y_true: np.ndarray, score: np.ndarray) -> float:
    pos = y_true == 1
    if pos.all() or not pos.any():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def macro_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    vals = [auc((y_true == k).astype(int), probs[:, k]) for k in range(probs.shape[1])
            if (y_true == k).any() and not (y_true == k).all()]
    return float(np.mean(vals)) if vals else float("nan")


def confusion(y_true, y_pred, n) -> list[list[int]]:
    m = np.zeros((n, n), dtype=np.int64)
    for a, b in zip(y_true, y_pred):
        m[int(a), int(b)] += 1
    return m.tolist()


def binom_ci(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval - the n=18 holdout lesson made this mandatory."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, z = k / n, 1.959964
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def incremental_test(y: np.ndarray, bp: np.ndarray, huy: np.ndarray, seed: int = 0) -> dict:
    """Cross-validated log-loss with and without the Huygens log-odds column.

    Both models are fit under the same 5-fold CV so the comparison is fair; the
    Huygens column is already out-of-fold, so this only asks about increments.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def cv_logloss(X: np.ndarray) -> tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        ll, acc = [], []
        for tr, te in skf.split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])
            idx = np.searchsorted(clf.classes_, y[te])
            ll.append(-np.mean(np.log(np.clip(p[np.arange(len(te)), idx], 1e-12, 1))))
            acc.append(float((clf.predict(X[te]) == y[te]).mean()))
        return float(np.mean(ll)), float(np.mean(acc))

    ll_bp, acc_bp = cv_logloss(bp)
    ll_both, acc_both = cv_logloss(np.column_stack([bp, huy]))
    ll_huy, acc_huy = cv_logloss(huy.reshape(len(y), -1))
    return {
        "logloss_bandpower": ll_bp,
        "logloss_bandpower_plus_huygens": ll_both,
        "logloss_huygens_only": ll_huy,
        "delta_logloss": ll_bp - ll_both,
        "acc_bandpower": acc_bp,
        "acc_bandpower_plus_huygens": acc_both,
        "acc_huygens_only": acc_huy,
        "huygens_adds_signal": bool(ll_both < ll_bp - 1e-4),
    }


def score_tasks(folds: dict, bp_feats: np.ndarray | None) -> list[dict]:
    y3, probs, n = folds["y"], folds["probs"], len(folds["y"])
    out = []

    # 3-class
    pred = probs.argmax(1)
    k = int((pred == y3).sum())
    lo, hi = binom_ci(k, n)
    r = {"task": "3class", "n": n, "acc": k / n, "acc_ci95": [lo, hi],
         "macro_auc": macro_auc(y3, probs),
         "majority": float(np.bincount(y3).max() / n),
         "confusion": confusion(y3, pred, 3)}
    if bp_feats is not None:
        r["incremental"] = incremental_test(y3, bp_feats, _logit(1 - probs[:, 0]))
    out.append(r)

    # patient vs HC
    yb = (y3 > 0).astype(int)
    score = 1 - probs[:, 0]
    predb = (score > 0.5).astype(int)
    k = int((predb == yb).sum())
    lo, hi = binom_ci(k, n)
    r = {"task": "binary_patient_vs_hc", "n": n, "acc": k / n, "acc_ci95": [lo, hi],
         "auc": auc(yb, score), "majority": float(max(yb.mean(), 1 - yb.mean())),
         "confusion": confusion(yb, predb, 2)}
    if bp_feats is not None:
        r["incremental"] = incremental_test(yb, bp_feats, _logit(score))
    out.append(r)

    # AD vs FTD, patients only. Renormalize to drop the HC mass.
    m = y3 > 0
    ya = (y3[m] == 2).astype(int)
    denom = probs[m][:, 1] + probs[m][:, 2]
    score = probs[m][:, 2] / np.maximum(denom, 1e-12)
    preda = (score > 0.5).astype(int)
    k = int((preda == ya).sum())
    lo, hi = binom_ci(k, int(m.sum()))
    r = {"task": "ad_vs_ftd", "n": int(m.sum()), "acc": k / int(m.sum()), "acc_ci95": [lo, hi],
         "auc": auc(ya, score), "majority": float(max(ya.mean(), 1 - ya.mean())),
         "confusion": confusion(ya, preda, 2)}
    if bp_feats is not None:
        r["incremental"] = incremental_test(ya, bp_feats[m], _logit(score))
    out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=Path, required=True, help="folds.jsonl from the LOSO run")
    ap.add_argument(
        "--bandpower",
        type=Path,
        default=Path("outputs/eeg/bandpower_baseline/subject_features.npz"),
        help="Baseline features, for the incremental shortcut test",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    folds = load_folds(args.folds)
    out_dir = args.out_dir or args.folds.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[folds] {len(folds['y'])} subjects scored", flush=True)

    bp_feats = None
    if args.bandpower.exists():
        z = np.load(args.bandpower, allow_pickle=False)
        order = {s: i for i, s in enumerate(z["subject_ids"].tolist())}
        missing = [s for s in folds["subject_ids"] if s not in order]
        if missing:
            print(f"[warn] {len(missing)} subjects absent from band-power file; skipping test")
        else:
            bp_feats = z["X"][[order[s] for s in folds["subject_ids"]]]
            print(f"[bandpower] aligned {bp_feats.shape}", flush=True)
    else:
        print(f"[warn] {args.bandpower} missing; skipping incremental test")

    results = {"n_subjects": len(folds["y"]), "tasks": score_tasks(folds, bp_feats)}
    if np.isfinite(folds["seconds"]).any():
        results["median_fold_seconds"] = float(np.nanmedian(folds["seconds"]))

    (out_dir / "loso_results.json").write_text(json.dumps(results, indent=2))

    lines = ["# Huygens detection, LOSO (ds004504)", "",
             f"{len(folds['y'])} subjects, one model trained per held-out subject.", "",
             "| task | n | acc | 95% CI | AUC | majority |", "|---|---:|---:|:--:|---:|---:|"]
    for r in results["tasks"]:
        a = r.get("auc", r.get("macro_auc", float("nan")))
        lo, hi = r["acc_ci95"]
        lines.append(
            f"| {r['task']} | {r['n']} | {r['acc']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{a:.3f} | {r['majority']:.3f} |"
        )
    if bp_feats is not None:
        lines += ["", "## Does Huygens add anything over band power?", "",
                  "| task | logloss BP | BP+Huy | Huy only | Δ | adds signal |",
                  "|---|---:|---:|---:|---:|:--:|"]
        for r in results["tasks"]:
            i = r["incremental"]
            lines.append(
                f"| {r['task']} | {i['logloss_bandpower']:.4f} | "
                f"{i['logloss_bandpower_plus_huygens']:.4f} | {i['logloss_huygens_only']:.4f} | "
                f"{i['delta_logloss']:+.4f} | {'yes' if i['huygens_adds_signal'] else 'NO'} |"
            )
    (out_dir / "LOSO_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
