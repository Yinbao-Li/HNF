# -*- coding: utf-8 -*-
"""Subject-level HC / AD / FTD contrasts under Huygens α (geometry lag only).

Reads ``per_epoch.json`` rows from ``run_eeg_huygens_deviation_event_invert_v4``
(or the clinical-group probe runner). Aggregates epoch → subject → group.

Primary scientific objects (propagation pattern):
  - distance-spectrum coefficients ``b0, b1, b2``
  - ``alpha_dev`` (||α−1|| scale)
  - probe gates ``delta_vs_ones``, ``delta_vs_geom`` (fit quality vs nulls)

Does **not** use lag≡0 / instantaneous as a clinical endpoint.

Example:
  PYTHONPATH=. python studies/eeg/analyze_eeg_huygens_clinical_groups.py \\
    --input-dir outputs/huygens_deviation/eeg_phase2_invert_v4 \\
    --output-dir outputs/huygens_deviation/eeg_huygens_clinical_groups_v4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.eeg_clinical import benjamini_hochberg

GROUPS = ("HC", "AD", "FTD")
CONTRASTS = (("HC", "AD"), ("HC", "FTD"), ("AD", "FTD"))
# Propagation-pattern features (Huygens α); MSE deltas are probes only.
FEATURES = (
    "b0",
    "b1",
    "b2",
    "alpha_dev",
    "delta_vs_ones",
    "delta_vs_geom",
    "rel_vs_geom",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Invert output dir containing seed_*/per_epoch.json",
    )
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _load_rows(input_dir: Path) -> list[dict]:
    rows: list[dict] = []
    seeds = sorted(input_dir.glob("seed_*/per_epoch.json"))
    if not seeds:
        flat = input_dir / "per_epoch.json"
        if flat.exists():
            rows = json.loads(flat.read_text())
        else:
            raise FileNotFoundError(f"No per_epoch.json under {input_dir}")
    else:
        for p in seeds:
            rows.extend(json.loads(p.read_text()))
    return rows


def _subject_table(rows: list[dict]) -> list[dict]:
    """Mean features per (subject, group), averaging epochs and seeds."""
    bucket: dict[str, dict] = {}
    for r in rows:
        sid = str(r["subject_id"])
        g = str(r.get("clinical_group") or "")
        if g not in GROUPS:
            continue
        if sid not in bucket:
            bucket[sid] = {"subject_id": sid, "clinical_group": g, "_vals": defaultdict(list)}
        elif bucket[sid]["clinical_group"] != g:
            raise ValueError(f"Inconsistent group for {sid}: {bucket[sid]['clinical_group']} vs {g}")
        for f in FEATURES:
            if f in r and np.isfinite(r[f]):
                bucket[sid]["_vals"][f].append(float(r[f]))
        bucket[sid]["_vals"]["_n_epochs"].append(1.0)

    out = []
    for sid, rec in sorted(bucket.items()):
        row = {"subject_id": sid, "clinical_group": rec["clinical_group"], "n_epochs": int(len(rec["_vals"]["_n_epochs"]))}
        for f in FEATURES:
            xs = rec["_vals"].get(f, [])
            row[f] = float(np.mean(xs)) if xs else float("nan")
        out.append(row)
    return out


def _mannwhitney_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Mann–Whitney U via normal approx (no scipy required)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    ranks = np.empty(n1 + n2, dtype=float)
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks[order] = np.arange(1, n1 + n2 + 1, dtype=float)
    # average ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    for i, c in enumerate(counts):
        if c > 1:
            idx = np.where(inv == i)[0]
            ranks[idx] = ranks[idx].mean()
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    mu = n1 * n2 / 2.0
    # tie correction
    tie = (counts**3 - counts).sum() / 12.0
    sigma2 = n1 * n2 * (n1 + n2 + 1) / 12.0 - n1 * n2 * tie / ((n1 + n2) * (n1 + n2 - 1))
    sigma = np.sqrt(max(sigma2, 1e-12))
    z = (u - mu + 0.5) / sigma  # continuity
    # two-sided normal
    from math import erfc

    p = erfc(abs(z) / np.sqrt(2.0))
    return float(min(max(p, 0.0), 1.0))


def _welch_t_p(a: np.ndarray, b: np.ndarray) -> float:
    """Approximate two-sided Welch p via normal tail (exploratory; small-n OK)."""
    from math import erfc

    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se2 = v1 / n1 + v2 / n2
    if se2 <= 0:
        return float("nan")
    t = (a.mean() - b.mean()) / np.sqrt(se2)
    return float(min(max(erfc(abs(t) / np.sqrt(2.0)), 0.0), 1.0))


def _group_vals(subjects: list[dict], group: str, feat: str) -> np.ndarray:
    return np.asarray([s[feat] for s in subjects if s["clinical_group"] == group], float)


def _boot_diff(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> dict:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 1 or len(b) < 1:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_ne0": float("nan")}
    obs = float(a.mean() - b.mean())
    boots = []
    for _ in range(n_boot):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)
        boots.append(float(aa.mean() - bb.mean()))
    arr = np.asarray(boots)
    # two-sided: fraction of boots on opposite side of 0 from obs, *2
    if obs >= 0:
        p = float(2.0 * min((arr <= 0).mean(), 0.5))
    else:
        p = float(2.0 * min((arr >= 0).mean(), 0.5))
    return {
        "mean_diff": obs,
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_ne0": p,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
    }


def analyze(subjects: list[dict], *, bootstrap: int, seed: int) -> dict:
    counts = {g: sum(1 for s in subjects if s["clinical_group"] == g) for g in GROUPS}
    group_means = {}
    for g in GROUPS:
        group_means[g] = {
            f: float(np.nanmean(_group_vals(subjects, g, f))) for f in FEATURES
        }
        group_means[g]["n"] = counts[g]

    contrasts = []
    p_mw = []
    for g1, g2 in CONTRASTS:
        for f in FEATURES:
            a = _group_vals(subjects, g1, f)
            b = _group_vals(subjects, g2, f)
            rng = np.random.default_rng(seed + 17 * len(contrasts) + 3)
            boot = _boot_diff(a, b, rng, bootstrap)
            mw = _mannwhitney_p(a, b)
            wt = _welch_t_p(a, b)
            row = {
                "contrast": f"{g1}_vs_{g2}",
                "feature": f,
                "mean_g1": float(np.nanmean(a)) if len(a) else float("nan"),
                "mean_g2": float(np.nanmean(b)) if len(b) else float("nan"),
                "mannwhitney_p": mw,
                "welch_p": wt,
                **{f"boot_{k}": v for k, v in boot.items()},
            }
            contrasts.append(row)
            p_mw.append(mw)

    p_arr = np.asarray(p_mw, float)
    reject, p_fdr = benjamini_hochberg(np.nan_to_num(p_arr, nan=1.0))
    for i, row in enumerate(contrasts):
        row["mannwhitney_p_fdr"] = float(p_fdr[i])
        row["fdr_reject_0.05"] = bool(reject[i] and np.isfinite(p_mw[i]))

    return {
        "n_subjects": len(subjects),
        "counts": counts,
        "group_means": group_means,
        "contrasts": contrasts,
        "subjects": subjects,
        "claim": (
            "Exploratory subject-level Huygens α pattern differences "
            "(geometry lag); not a clinical biomarker claim."
        ),
    }


def _write_md(result: dict, out_dir: Path) -> None:
    lines = [
        "# Huygens α — HC / AD / FTD group contrasts",
        "",
        f"- subjects: **{result['n_subjects']}** "
        f"(HC={result['counts']['HC']}, AD={result['counts']['AD']}, FTD={result['counts']['FTD']})",
        f"- {result['claim']}",
        "",
        "## Group means (subject-level)",
        "",
        "| group | n | " + " | ".join(FEATURES) + " |",
        "|---|---:|" + "|".join(["---:" ] * len(FEATURES)) + "|",
    ]
    for g in GROUPS:
        gm = result["group_means"][g]
        cells = " | ".join(f"{gm[f]:.4f}" if np.isfinite(gm[f]) else "nan" for f in FEATURES)
        lines.append(f"| {g} | {gm['n']} | {cells} |")
    lines += ["", "## Contrasts (Mann–Whitney + subject bootstrap)", ""]
    lines.append(
        "| contrast | feature | Δmean | boot CI | MW p | FDR p | reject |"
    )
    lines.append("|---|---|---:|---|---:|---:|:---:|")
    for c in result["contrasts"]:
        d = c["boot_mean_diff"]
        ci = f"[{c['boot_ci_lo']:.4f}, {c['boot_ci_hi']:.4f}]"
        lines.append(
            f"| {c['contrast']} | `{c['feature']}` | {d:.4f} | {ci} | "
            f"{c['mannwhitney_p']:.4g} | {c['mannwhitney_p_fdr']:.4g} | "
            f"{'Y' if c['fdr_reject_0.05'] else ''} |"
        )
    (out_dir / "GROUP_DIFF.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir) if args.output_dir else input_dir / "clinical_groups"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(input_dir)
    subjects = _subject_table(rows)
    result = analyze(subjects, bootstrap=args.bootstrap, seed=args.seed)
    (out_dir / "group_diff.json").write_text(json.dumps(result, indent=2))
    (out_dir / "subject_table.json").write_text(json.dumps(subjects, indent=2))
    _write_md(result, out_dir)
    n_rej = sum(1 for c in result["contrasts"] if c["fdr_reject_0.05"])
    print(
        f"[huygens-clinical] subjects={result['n_subjects']} "
        f"counts={result['counts']} FDR rejects={n_rej}/{len(result['contrasts'])}"
    )
    print(f"[huygens-clinical] wrote {out_dir / 'GROUP_DIFF.md'}")


if __name__ == "__main__":
    main()
