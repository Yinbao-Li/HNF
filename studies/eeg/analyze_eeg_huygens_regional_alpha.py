# -*- coding: utf-8 -*-
"""Regional block α heatmaps and HC/AD/FTD contrasts from Huygens clinical probe.

Aggregates per-epoch α (19×19) → 4×4 clinical region blocks, then subject → group.

Example:
  PYTHONPATH=. python studies/eeg/analyze_eeg_huygens_regional_alpha.py \\
    --input-dir outputs/huygens_deviation/eeg_huygens_clinical_probe_v1 \\
    --output-dir outputs/huygens_deviation/eeg_huygens_clinical_probe_v1/regional_blocks
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.eeg_clinical import benjamini_hochberg
from hnf.eeg_dataset import STANDARD_10_20
from hnf.eeg_geometry import REGION_CHANNELS, region_index_masks

GROUPS = ("HC", "AD", "FTD")
REGIONS = tuple(REGION_CHANNELS.keys())
CONTRASTS = (("HC", "AD"), ("HC", "FTD"), ("AD", "FTD"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _region_block_matrix(alpha: np.ndarray) -> np.ndarray:
    """Mean α over electrode pairs in each clinical region block → (R,R)."""
    masks = region_index_masks(STANDARD_10_20)
    r = len(REGIONS)
    out = np.zeros((r, r), dtype=np.float64)
    for i, ri in enumerate(REGIONS):
        idx_i = masks[ri].numpy().nonzero()[0]
        for j, rj in enumerate(REGIONS):
            idx_j = masks[rj].numpy().nonzero()[0]
            block = alpha[np.ix_(idx_i, idx_j)]
            if block.size == 0:
                out[i, j] = np.nan
            else:
                # drop self-edges on diagonal blocks only
                if ri == rj and block.shape[0] == block.shape[1]:
                    off = block[~np.eye(block.shape[0], dtype=bool)]
                    out[i, j] = float(np.mean(off)) if off.size else float(np.mean(block))
                else:
                    out[i, j] = float(np.mean(block))
    return out


def _load_epoch_alphas(input_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for seed_dir in sorted(input_dir.glob("seed_*/per_epoch.json")):
        seed = int(seed_dir.parent.name.split("_")[1])
        meta = {r["source_id"]: r for r in json.loads(seed_dir.read_text())}
        alpha_dir = seed_dir.parent / "alpha"
        for sid, m in meta.items():
            npz = alpha_dir / f"{sid}.npz"
            if not npz.exists():
                continue
            d = np.load(npz)
            a = np.asarray(d["alpha"], float)
            if a.ndim == 3:
                a = a.mean(axis=-1)
            rows.append(
                {
                    "source_id": sid,
                    "subject_id": m["subject_id"],
                    "clinical_group": m["clinical_group"],
                    "seed": seed,
                    "alpha": a,
                    "blocks": _region_block_matrix(a),
                }
            )
    return rows


def _subject_blocks(epoch_rows: list[dict]) -> list[dict]:
    bucket: dict[str, dict] = {}
    for r in epoch_rows:
        sid = r["subject_id"]
        if sid not in bucket:
            bucket[sid] = {
                "subject_id": sid,
                "clinical_group": r["clinical_group"],
                "blocks": [],
            }
        bucket[sid]["blocks"].append(r["blocks"])
    out = []
    for sid, rec in sorted(bucket.items()):
        mats = np.stack(rec["blocks"], axis=0)
        mean_b = mats.mean(axis=0)
        flat = {f"block_{REGIONS[i]}_{REGIONS[j]}": float(mean_b[i, j]) for i in range(4) for j in range(4)}
        out.append(
            {
                "subject_id": sid,
                "clinical_group": rec["clinical_group"],
                "blocks": mean_b,
                "n_epochs": int(mats.shape[0]),
                **flat,
            }
        )
    return out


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
            ranks[np.where(inv == i)[0]] = ranks[np.where(inv == i)[0]].mean()
    r1 = ranks[:n1].sum()
    u = min(r1 - n1 * (n1 + 1) / 2, n1 * n2 - (r1 - n1 * (n1 + 1) / 2))
    tie = (counts**3 - counts).sum() / 12.0
    sigma2 = n1 * n2 * (n1 + n2 + 1) / 12.0 - n1 * n2 * tie / ((n1 + n2) * (n1 + n2 - 1))
    z = (u - n1 * n2 / 2 + 0.5) / np.sqrt(max(sigma2, 1e-12))
    return float(min(max(erfc(abs(z) / np.sqrt(2.0)), 0.0), 1.0))


def _group_contrasts(subjects: list[dict]) -> list[dict]:
    feats = [f"block_{REGIONS[i]}_{REGIONS[j]}" for i in range(4) for j in range(4)]
    rows = []
    pvals = []
    for g1, g2 in CONTRASTS:
        for f in feats:
            a = np.asarray([s[f] for s in subjects if s["clinical_group"] == g1], float)
            b = np.asarray([s[f] for s in subjects if s["clinical_group"] == g2], float)
            p = _mannwhitney_p(a, b)
            rows.append(
                {
                    "contrast": f"{g1}_vs_{g2}",
                    "feature": f,
                    "mean_g1": float(np.nanmean(a)),
                    "mean_g2": float(np.nanmean(b)),
                    "delta": float(np.nanmean(a) - np.nanmean(b)),
                    "mannwhitney_p": p,
                }
            )
            pvals.append(p)
    reject, q = benjamini_hochberg(np.nan_to_num(np.asarray(pvals), nan=1.0))
    for i, row in enumerate(rows):
        row["fdr_p"] = float(q[i])
        row["fdr_reject"] = bool(reject[i] and np.isfinite(pvals[i]))
    return rows


def _plot_group_blocks(subjects: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    group_mats = {}
    for g in GROUPS:
        mats = [s["blocks"] for s in subjects if s["clinical_group"] == g]
        group_mats[g] = np.nanmean(np.stack(mats, axis=0), axis=0) if mats else np.full((4, 4), np.nan)

    vmin = min(np.nanmin(group_mats[g]) for g in GROUPS)
    vmax = max(np.nanmax(group_mats[g]) for g in GROUPS)

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.2))
    for ax, g in zip(axes.flat[:3], GROUPS):
        im = ax.imshow(group_mats[g], cmap="magma", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(f"{g} (n={sum(1 for s in subjects if s['clinical_group']==g)})")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(REGIONS, rotation=35, ha="right", fontsize=7)
        ax.set_yticklabels(REGIONS, fontsize=7)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{group_mats[g][i,j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=axes.flat[:3], fraction=0.03, pad=0.02)

    diffs = [("HC−AD", group_mats["HC"] - group_mats["AD"]), ("HC−FTD", group_mats["HC"] - group_mats["FTD"])]
    dmax = max(np.nanmax(np.abs(d)) for _, d in diffs)
    for ax, (title, dmat) in zip(axes.flat[3:5], diffs):
        im2 = ax.imshow(dmat, cmap="RdBu_r", vmin=-dmax, vmax=dmax, aspect="equal")
        ax.set_title(title)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(REGIONS, rotation=35, ha="right", fontsize=7)
        ax.set_yticklabels(REGIONS, fontsize=7)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{dmat[i,j]:+.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im2, ax=axes.flat[3:5], fraction=0.03, pad=0.02)
    axes.flat[5].axis("off")
    fig.suptitle("Huygens α — regional block means (subject-aggregated)", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "regional_block_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "regional_block_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_ordered_alpha(subjects: list[dict], input_dir: Path, out_dir: Path) -> None:
    """Group-mean 19×19 α with electrodes sorted by clinical region."""
    masks = region_index_masks(STANDARD_10_20)
    order: list[int] = []
    for reg in REGIONS:
        order.extend(masks[reg].numpy().nonzero()[0].tolist())
    names = [STANDARD_10_20[i] for i in order]

    # subject mean full alpha
    subj_alpha: dict[str, np.ndarray] = defaultdict(list)
    subj_group: dict[str, str] = {}
    for seed_dir in sorted(input_dir.glob("seed_*/per_epoch.json")):
        meta = {r["source_id"]: r for r in json.loads(seed_dir.read_text())}
        alpha_dir = seed_dir.parent / "alpha"
        for sid, m in meta.items():
            npz = alpha_dir / f"{sid}.npz"
            if not npz.exists():
                continue
            a = np.asarray(np.load(npz)["alpha"], float)
            if a.ndim == 3:
                a = a.mean(-1)
            subj_alpha[m["subject_id"]].append(a)
            subj_group[m["subject_id"]] = m["clinical_group"]

    group_alpha = {}
    for g in GROUPS:
        mats = []
        for sid, arrs in subj_alpha.items():
            if subj_group[sid] != g:
                continue
            mats.append(np.mean(np.stack(arrs, axis=0), axis=0))
        if mats:
            gm = np.mean(np.stack(mats, axis=0), axis=0)
            group_alpha[g] = gm[np.ix_(order, order)]
        else:
            group_alpha[g] = np.full((len(order), len(order)), np.nan)

    vmin = min(np.nanmin(group_alpha[g]) for g in GROUPS)
    vmax = max(np.nanmax(group_alpha[g]) for g in GROUPS)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, g in zip(axes, GROUPS):
        im = ax.imshow(group_alpha[g], cmap="magma", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(g)
        ax.set_xticks(range(len(order)))
        ax.set_yticks(range(len(order)))
        ax.set_xticklabels(names, rotation=90, fontsize=5)
        ax.set_yticklabels(names, fontsize=5)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle("Group-mean Huygens α (electrodes ordered by region)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "group_alpha_ordered.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "group_alpha_ordered.pdf", bbox_inches="tight")
    plt.close(fig)


def _write_md(subjects: list[dict], contrasts: list[dict], out_dir: Path) -> None:
    lines = [
        "# Regional block α — HC / AD / FTD",
        "",
        f"- subjects: {len(subjects)}",
        "- blocks: mean α over electrode pairs in frontal / temporal / central / posterior",
        "",
        "## Significant block contrasts (FDR ≤ 0.05)",
        "",
    ]
    sig = [c for c in contrasts if c.get("fdr_reject")]
    if not sig:
        lines.append("_None._")
    else:
        for c in sig:
            lines.append(
                f"- {c['contrast']} `{c['feature']}`: Δ={c['delta']:.4f}, "
                f"p={c['mannwhitney_p']:.4g}, FDR={c['fdr_p']:.4g}"
            )
    lines += ["", "## All block contrasts", "", "| contrast | block | Δ | MW p | FDR |", "|---|---|---:|---:|---:|"]
    for c in contrasts:
        lines.append(
            f"| {c['contrast']} | `{c['feature']}` | {c['delta']:.4f} | "
            f"{c['mannwhitney_p']:.4g} | {c['fdr_p']:.4g} |"
        )
    (out_dir / "REGIONAL_DIFF.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.input_dir) / "regional_blocks"
    out_dir.mkdir(parents=True, exist_ok=True)

    epoch_rows = _load_epoch_alphas(Path(args.input_dir))
    subjects = _subject_blocks(epoch_rows)
    contrasts = _group_contrasts(subjects)

    result = {
        "n_subjects": len(subjects),
        "regions": list(REGIONS),
        "subjects": [
            {"subject_id": s["subject_id"], "clinical_group": s["clinical_group"], "blocks": s["blocks"].tolist()}
            for s in subjects
        ],
        "contrasts": contrasts,
    }
    (out_dir / "regional_group_diff.json").write_text(json.dumps(result, indent=2))
    _plot_group_blocks(subjects, out_dir)
    _plot_ordered_alpha(subjects, Path(args.input_dir), out_dir)
    _write_md(subjects, contrasts, out_dir)
    n_sig = sum(1 for c in contrasts if c.get("fdr_reject"))
    print(f"[regional-α] subjects={len(subjects)} FDR sig={n_sig}/{len(contrasts)} → {out_dir}")


if __name__ == "__main__":
    main()
