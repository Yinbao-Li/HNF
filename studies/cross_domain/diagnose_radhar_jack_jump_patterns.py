#!/usr/bin/env python
"""Diagnose jack–jump spatial pattern features on RadHAR (raw cues + model E).

  python studies/cross_domain/diagnose_radhar_jack_jump_patterns.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.radhar_cls_dataset import ACTIVITY_TO_IDX, RadHARClsDataset
from hnf.radhar_io import ACTIVITIES, CLS_FEATURE_NAMES
from hnf.radhar_spatial_wave_cls import (
    RadHARSpatialPatternClsModel,
    default_range_centers_m,
    reshape_rich_to_range,
)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 1e-12 else 0.0


def traj_amp(z: np.ndarray) -> np.ndarray:
    return z.max(axis=-1) - z.min(axis=-1)


def spatial_moments(e_rt: np.ndarray, range_m: np.ndarray) -> dict[str, np.ndarray]:
    """e_rt: (N, T, R) → trajectories and amps."""
    p = e_rt / np.maximum(e_rt.sum(axis=-1, keepdims=True), 1e-8)
    r = range_m.reshape(1, 1, -1)
    mu = (p * r).sum(axis=-1)
    var = (p * (r - mu[..., None]) ** 2).sum(axis=-1)
    sigma = np.sqrt(np.maximum(var, 0.0))
    peak = range_m[e_rt.argmax(axis=-1)]
    # near/far energy ratio (first vs last third of bins)
    rbins = e_rt.shape[-1]
    n1, n2 = rbins // 3, 2 * rbins // 3
    near = e_rt[..., :n1].sum(-1)
    far = e_rt[..., n2:].sum(-1)
    nf = near / np.maximum(far, 1e-8)
    return {
        "centroid_amp": traj_amp(mu),
        "width_amp": traj_amp(sigma),
        "peak_amp": traj_amp(peak),
        "nearfar_amp": traj_amp(np.log1p(nf)),
        "centroid_mean": mu.mean(-1),
        "width_mean": sigma.mean(-1),
        "peak_mean": peak.mean(-1),
        "nearfar_mean": np.log1p(nf).mean(-1),
    }


def summarize(feats: dict[str, np.ndarray], y: np.ndarray) -> dict:
    jack, jump = ACTIVITY_TO_IDX["jack"], ACTIVITY_TO_IDX["jump"]
    out = {}
    for name, v in feats.items():
        out[name] = {
            "jack_mean": float(v[y == jack].mean()),
            "jump_mean": float(v[y == jump].mean()),
            "d_jack_minus_jump": cohens_d(v[y == jack], v[y == jump]),
            "d_jump_minus_jack": cohens_d(v[y == jump], v[y == jack]),
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/radhar/Data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/mmwave/radhar_cls_cache"))
    p.add_argument("--ckpt", type=Path,
                   default=Path("outputs/mmwave/radhar_spatial_pattern_t120/best.pt"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/mmwave/radhar_jack_jump_pattern_diag"))
    p.add_argument("--t-steps", type=int, default=120)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    range_m = default_range_centers_m(24).numpy()

    ds = RadHARClsDataset(
        args.data_dir, "test", augment=False,
        n_range_bins=24, t_steps=args.t_steps, stride_frames=10,
        feature_mode="rich", include_range_doppler=True, n_doppler_bins=8,
        cache_dir=args.cache_dir,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    ys = []
    cue_energy = {name: [] for name in CLS_FEATURE_NAMES}
    cue_energy["doppler"] = []
    model_e = []

    model = None
    if args.ckpt.exists():
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = RadHARSpatialPatternClsModel(
            n_channels=ds.n_channels, n_range_bins=24, n_doppler_bins=8, embed_dim=64,
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

    with torch.no_grad():
        for batch in loader:
            x = batch["x"]
            y = batch["y"].numpy()
            ys.append(y)
            xr = reshape_rich_to_range(x, n_range_bins=24, n_doppler_bins=8)  # (B,F,R,T)
            # cues 0..4, doppler = mean over doppler channels
            for i, name in enumerate(CLS_FEATURE_NAMES):
                # use abs as energy proxy on cue map
                e = xr[:, i].abs().permute(0, 2, 1).numpy()  # (B,T,R)
                cue_energy[name].append(e)
            dop = xr[:, 5:].abs().mean(1).permute(0, 2, 1).numpy()
            cue_energy["doppler"].append(dop)
            if model is not None:
                out = model(x.to(device), return_fields=True)
                model_e.append(out["energy_rt"].cpu().numpy())

    y = np.concatenate(ys)
    report = {"n_test": int(len(y)), "per_cue_raw": {}, "model_energy": None}

    lines = [
        "# Jack–Jump spatial pattern diagnosis",
        "",
        "Cohen's d on test set. Want: width→jack (d_jack−jump≫0), jump-specific (d_jump−jack≫0).",
        "",
        "## Raw cue energy maps (no trained frontend)",
        "",
        "| cue | feature | jack | jump | d(jack−jump) | d(jump−jack) |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for cue, chunks in cue_energy.items():
        e = np.concatenate(chunks, axis=0)
        feats = spatial_moments(e, range_m)
        report["per_cue_raw"][cue] = summarize(feats, y)
        for feat_name, stats in report["per_cue_raw"][cue].items():
            lines.append(
                f"| {cue} | {feat_name} | {stats['jack_mean']:.3f} | {stats['jump_mean']:.3f} "
                f"| {stats['d_jack_minus_jump']:.3f} | {stats['d_jump_minus_jack']:.3f} |"
            )

    if model_e:
        e = np.concatenate(model_e, axis=0)
        feats = spatial_moments(e, range_m)
        report["model_energy"] = summarize(feats, y)
        lines += ["", "## Trained pattern-model E(t,r)", "",
                  "| feature | jack | jump | d(jack−jump) | d(jump−jack) |",
                  "|---|---:|---:|---:|---:|"]
        for feat_name, stats in report["model_energy"].items():
            lines.append(
                f"| {feat_name} | {stats['jack_mean']:.3f} | {stats['jump_mean']:.3f} "
                f"| {stats['d_jack_minus_jump']:.3f} | {stats['d_jump_minus_jack']:.3f} |"
            )

    # pick best jump-specific features: max d_jump_minus_jack among amp-like
    candidates = []
    for cue, block in report["per_cue_raw"].items():
        for feat, stats in block.items():
            if feat.endswith("_amp") or feat.endswith("_mean"):
                candidates.append((stats["d_jump_minus_jack"], f"{cue}:{feat}", stats))
    candidates.sort(reverse=True)
    lines += ["", "## Best jump−jack separators (raw cues)", ""]
    for d, name, stats in candidates[:8]:
        lines.append(f"- **{name}**: d(jump−jack)={d:.3f} (jack={stats['jack_mean']:.3f}, jump={stats['jump_mean']:.3f})")

    jack_cands = []
    for cue, block in report["per_cue_raw"].items():
        for feat, stats in block.items():
            jack_cands.append((stats["d_jack_minus_jump"], f"{cue}:{feat}", stats))
    jack_cands.sort(reverse=True)
    lines += ["", "## Best jack−jump separators (raw cues)", ""]
    for d, name, stats in jack_cands[:8]:
        lines.append(f"- **{name}**: d(jack−jump)={d:.3f}")

    (args.output_dir / "SUMMARY.json").write_text(json.dumps(report, indent=2))
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"\n[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
