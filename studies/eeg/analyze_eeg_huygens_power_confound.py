# -*- coding: utf-8 -*-
"""Band-power confound control for Huygens α group differences.

The alpha-band probe produced same-direction shifts across every region block,
which is the signature of a global amplitude effect rather than a spatial
propagation pattern. This script regresses per-subject log band power (and
optionally age) out of each α feature before repeating the group contrasts.

Example:
  PYTHONPATH=. python studies/eeg/analyze_eeg_huygens_power_confound.py \\
    --input-dir outputs/huygens_deviation/eeg_huygens_clinical_probe_alpha_v1 \\
    --band alpha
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

from hnf.eeg_clinical import benjamini_hochberg, welch_band_powers
from hnf.eeg_dataset import EEGDataset, _read_participants_full

GROUPS = ("HC", "AD", "FTD")
CONTRASTS = (("HC", "AD"), ("HC", "FTD"), ("AD", "FTD"))
FEATURES = ("b0", "b1", "b2", "alpha_dev", "delta_vs_ones", "rel_vs_geom")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--band", type=str, default="alpha")
    p.add_argument("--sample-rate", type=int, default=128)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--max-epochs-per-subject", type=int, default=8)
    p.add_argument(
        "--control-age",
        action="store_true",
        help="Also regress out participant age (from participants.tsv)",
    )
    p.add_argument(
        "--features",
        type=str,
        default="",
        help="Comma-separated feature names; default = graph-α features. "
        "Use 'auto' to take every numeric field in per_epoch.json.",
    )
    p.add_argument("--output-dir", type=str, default="")
    return p.parse_args()


def _subject_age(data_dir: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in _read_participants_full(Path(data_dir)):
        raw = row.get("Age") or row.get("age")
        try:
            out[str(row["participant_id"])] = float(raw)
        except (TypeError, ValueError):
            continue
    return out


_SKIP_FIELDS = {"seed", "label", "n_stations"}


def _resolve_features(input_dir: Path, spec: str) -> tuple[str, ...]:
    if spec and spec != "auto":
        return tuple(f.strip() for f in spec.split(",") if f.strip())
    if not spec:
        return FEATURES
    probe = next(iter(sorted(input_dir.glob("seed_*/per_epoch.json"))), None)
    if probe is None:
        raise FileNotFoundError(f"No per_epoch.json under {input_dir}")
    first = json.loads(probe.read_text())[0]
    return tuple(
        k
        for k, v in first.items()
        if k not in _SKIP_FIELDS and isinstance(v, (int, float)) and not isinstance(v, bool)
    )


def _subject_alpha_features(input_dir: Path, features: tuple[str, ...]) -> dict[str, dict]:
    """Subject-mean features from per_epoch.json across seeds."""
    vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    group: dict[str, str] = {}
    for p in sorted(input_dir.glob("seed_*/per_epoch.json")):
        for r in json.loads(p.read_text()):
            sid = str(r["subject_id"])
            group[sid] = str(r["clinical_group"])
            for f in features:
                v = r.get(f)
                if v is not None and np.isfinite(v):
                    vals[sid][f].append(float(v))
    out = {}
    for sid, d in vals.items():
        out[sid] = {"clinical_group": group[sid]}
        for f in features:
            out[sid][f] = float(np.mean(d[f])) if d[f] else float("nan")
    return out


def _subject_band_power(
    data_dir: str, band: str, sample_rate: int, epoch_sec: float, cap: int
) -> dict[str, float]:
    """Mean log band power per subject across splits."""
    acc: dict[str, list[float]] = defaultdict(list)
    key = f"bp_{band}"
    for split in ("train", "val", "test"):
        ds = EEGDataset(
            data_dir=data_dir,
            split=split,
            sample_rate=sample_rate,
            epoch_sec=epoch_sec,
            stride_sec=epoch_sec,
            synthetic_if_missing=False,
            cache_resampled=True,
        )
        seen: dict[str, int] = defaultdict(int)
        for i in range(len(ds)):
            rec = ds[i]
            sid = str(rec["subject_id"])
            if seen[sid] >= cap:
                continue
            seen[sid] += 1
            bp = welch_band_powers(rec["x"].numpy(), sample_rate)
            v = bp.get(key, float("nan"))
            if np.isfinite(v):
                acc[sid].append(float(v))
    return {sid: float(np.mean(v)) for sid, v in acc.items() if v}


def _residualize(y: np.ndarray, covariates: list[np.ndarray]) -> np.ndarray:
    """Residuals of y after OLS on [1, *covariates]."""
    ok = np.isfinite(y)
    for c in covariates:
        ok &= np.isfinite(c)
    res = np.full_like(y, np.nan, dtype=float)
    if ok.sum() < 3 + len(covariates):
        return res
    A = np.stack([np.ones(ok.sum())] + [c[ok] for c in covariates], axis=1)
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    res[ok] = y[ok] - A @ coef
    return res


def _mannwhitney_p(a: np.ndarray, b: np.ndarray) -> float:
    from math import erfc

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(n1 + n2, float)
    ranks[order] = np.arange(1, n1 + n2 + 1, dtype=float)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    for i, c in enumerate(counts):
        if c > 1:
            idx = np.where(inv == i)[0]
            ranks[idx] = ranks[idx].mean()
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u = min(u1, n1 * n2 - u1)
    tie = (counts**3 - counts).sum() / 12.0
    sigma2 = n1 * n2 * (n1 + n2 + 1) / 12.0 - n1 * n2 * tie / ((n1 + n2) * (n1 + n2 - 1))
    z = (u - n1 * n2 / 2.0 + 0.5) / np.sqrt(max(sigma2, 1e-12))
    return float(min(max(erfc(abs(z) / np.sqrt(2.0)), 0.0), 1.0))


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir) if args.output_dir else input_dir / "power_confound"
    out_dir.mkdir(parents=True, exist_ok=True)

    features = _resolve_features(input_dir, args.features)
    feats = _subject_alpha_features(input_dir, features)
    power = _subject_band_power(
        args.data_dir, args.band, args.sample_rate, args.epoch_sec, args.max_epochs_per_subject
    )

    ages = _subject_age(args.data_dir) if args.control_age else {}
    sids = sorted(s for s in feats if s in power and (not args.control_age or s in ages))
    groups = np.array([feats[s]["clinical_group"] for s in sids])
    bp = np.array([power[s] for s in sids], float)
    covariates = [bp]
    covariate_names = ["log_band_power"]
    if args.control_age:
        covariates.append(np.array([ages[s] for s in sids], float))
        covariate_names.append("age")

    # Does band power itself separate the groups?
    power_contrasts = []
    for g1, g2 in CONTRASTS:
        a = bp[groups == g1]
        b = bp[groups == g2]
        power_contrasts.append(
            {
                "contrast": f"{g1}_vs_{g2}",
                "delta_log_power": float(np.mean(a) - np.mean(b)),
                "mannwhitney_p": _mannwhitney_p(a, b),
            }
        )

    rows = []
    praw, padj_src = [], []
    for f in features:
        y = np.array([feats[s][f] for s in sids], float)
        y_res = _residualize(y, covariates)
        r = np.corrcoef(y[np.isfinite(y) & np.isfinite(bp)], bp[np.isfinite(y) & np.isfinite(bp)])[0, 1]
        for g1, g2 in CONTRASTS:
            p_raw = _mannwhitney_p(y[groups == g1], y[groups == g2])
            p_adj = _mannwhitney_p(y_res[groups == g1], y_res[groups == g2])
            rows.append(
                {
                    "feature": f,
                    "contrast": f"{g1}_vs_{g2}",
                    "corr_feature_power": float(r),
                    "p_raw": p_raw,
                    "p_power_controlled": p_adj,
                }
            )
            praw.append(p_raw)
            padj_src.append(p_adj)

    _, q_raw = benjamini_hochberg(np.nan_to_num(np.asarray(praw), nan=1.0))
    rej_adj, q_adj = benjamini_hochberg(np.nan_to_num(np.asarray(padj_src), nan=1.0))
    for i, row in enumerate(rows):
        row["fdr_raw"] = float(q_raw[i])
        row["fdr_power_controlled"] = float(q_adj[i])
        row["survives"] = bool(rej_adj[i] and np.isfinite(padj_src[i]))

    n_surv = sum(1 for r in rows if r["survives"])
    result = {
        "band": args.band,
        "covariates": covariate_names,
        "features": list(features),
        "n_subjects": len(sids),
        "group_counts": {g: int((groups == g).sum()) for g in GROUPS},
        "band_power_group_contrasts": power_contrasts,
        "contrasts": rows,
        "n_surviving": n_surv,
    }
    (out_dir / "power_confound.json").write_text(json.dumps(result, indent=2))

    lines = [
        f"# Confound control — {args.band} band",
        "",
        f"- subjects: {len(sids)}",
        f"- covariates removed: {', '.join(covariate_names)}",
        "- question: do α group differences survive removing these covariates?",
        "",
        "## Does band power itself differ by group?",
        "",
        "| contrast | Δ log power | MW p |",
        "|---|---:|---:|",
    ]
    for c in power_contrasts:
        lines.append(f"| {c['contrast']} | {c['delta_log_power']:.4f} | {c['mannwhitney_p']:.4g} |")
    lines += [
        "",
        "## α contrasts before / after power control",
        "",
        "| feature | contrast | r(feat,power) | FDR raw | FDR controlled | survives |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['feature']}` | {r['contrast']} | {r['corr_feature_power']:+.3f} | "
            f"{r['fdr_raw']:.4g} | {r['fdr_power_controlled']:.4g} | "
            f"{'Y' if r['survives'] else ''} |"
        )
    lines += [
        "",
        f"**{n_surv}/{len(rows)} contrasts survive band-power control.**",
        "",
        "If few survive, the α group effect is an amplitude effect, not a"
        " propagation-pattern effect.",
    ]
    (out_dir / "POWER_CONFOUND.md").write_text("\n".join(lines) + "\n")
    print(f"[power-confound] {args.band}: {n_surv}/{len(rows)} survive → {out_dir}")


if __name__ == "__main__":
    main()
