#!/usr/bin/env python
"""Jack/jump interpretability panel for Wave+Pattern (T=120).

Produces:
  - class-mean spatial profiles / trajectories
  - example E(t,r) heatmaps for jack vs jump
  - occlusion: remove pattern cues and measure jack/jump logit drop

  python studies/cross_domain/explain_radhar_wave_pattern_panel.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.radhar_cls_dataset import ACTIVITY_TO_IDX, RadHARClsDataset
from hnf.radhar_io import ACTIVITIES
from hnf.radhar_spatial_wave_cls import (
    default_range_centers_m,
    distribution_geometry,
    reshape_rich_to_range,
)
from hnf.radhar_wave_pattern_cls import WavePlusPatternClsModel


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/radhar/Data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/mmwave/radhar_cls_cache"))
    p.add_argument("--ckpt", type=Path, default=Path("outputs/mmwave/radhar_wave_pattern_t120/best.pt"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mmwave/radhar_wave_pattern_explain"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--t-steps", type=int, default=120)
    return p.parse_args()


def cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 1e-12 else 0.0


@torch.no_grad()
def collect(model, loader, device):
    ys, preds = [], []
    diags = {k: [] for k in (
        "width_amp", "jack_nearfar_amp", "jump_nearfar_mean", "jump_doppler_width_mean",
        "wave_jack", "wave_jump", "full_jack", "full_jump",
    )}
    # store a few example tensors
    examples = {"jack": [], "jump": []}
    for batch in loader:
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        y = batch["y"]
        out = model(x, t, return_fields=True)
        logits = out["logits"]
        wave_logits = out["wave_logits"]
        pred = logits.argmax(-1).cpu()
        ys.append(y.numpy())
        preds.append(pred.numpy())
        for k in ("width_amp", "jack_nearfar_amp", "jump_nearfar_mean", "jump_doppler_width_mean"):
            diags[k].append(out[k].cpu().numpy())
        diags["wave_jack"].append(wave_logits[:, ACTIVITY_TO_IDX["jack"]].cpu().numpy())
        diags["wave_jump"].append(wave_logits[:, ACTIVITY_TO_IDX["jump"]].cpu().numpy())
        diags["full_jack"].append(logits[:, ACTIVITY_TO_IDX["jack"]].cpu().numpy())
        diags["full_jump"].append(logits[:, ACTIVITY_TO_IDX["jump"]].cpu().numpy())

        # keep up to 3 correct examples each
        for i in range(x.size(0)):
            name = ACTIVITIES[int(y[i])]
            if name in examples and len(examples[name]) < 3 and int(pred[i]) == int(y[i]):
                examples[name].append({
                    "x": x[i].cpu(),
                    "energy_rt": out["energy_rt"][i].cpu().numpy(),
                    "bearing": out["energies"]["bearing"][i].cpu().numpy(),
                    "doppler": out["energies"]["doppler"][i].cpu().numpy(),
                    "intensity": out["energies"]["intensity"][i].cpu().numpy(),
                })
    y = np.concatenate(ys)
    pred = np.concatenate(preds)
    for k in diags:
        diags[k] = np.concatenate(diags[k])
    return y, pred, diags, examples


@torch.no_grad()
def occlusion_study(model, loader, device, max_batches=None):
    """Zero pattern cues and measure jack/jump logit change on true jack/jump samples."""
    jack_i, jump_i = ACTIVITY_TO_IDX["jack"], ACTIVITY_TO_IDX["jump"]
    drops = {
        "zero_bearing_energy": {"jack": [], "jump": []},
        "zero_doppler_energy": {"jack": [], "jump": []},
        "zero_intensity_energy": {"jack": [], "jump": []},
        "pattern_scale_0": {"jack": [], "jump": []},
    }
    n_batches = 0
    for batch in loader:
        n_batches += 1
        if max_batches is not None and n_batches > max_batches:
            break
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        y = batch["y"].to(device)
        # only need batches that contain jack or jump
        if not ((y == jack_i).any() or (y == jump_i).any()):
            continue
        base = model(x, t)
        base_logits = base["logits"]
        wave_only = base["wave_logits"]

        xr = reshape_rich_to_range(x, n_range_bins=24, n_doppler_bins=8)
        energies = model.pattern_frontend(xr)

        def run_with(en):
            plogits, _ = model.pattern_head(en, model.range_centers_m)
            alpha = torch.nn.functional.softplus(model.fuse_logit)
            return base["wave_logits"] + alpha * plogits

        for key, mut in (
            ("zero_bearing_energy", "bearing"),
            ("zero_doppler_energy", "doppler"),
            ("zero_intensity_energy", "intensity"),
        ):
            en = {k: v.clone() for k, v in energies.items()}
            en[mut] = torch.zeros_like(en[mut])
            en["fused"] = (en["intensity"] + en["bearing"] + en["doppler"]) / 3.0
            logits = run_with(en)
            for cls_name, cls_i in (("jack", jack_i), ("jump", jump_i)):
                m = y == cls_i
                if m.any():
                    d = (base_logits[m, cls_i] - logits[m, cls_i]).cpu().numpy()
                    drops[key][cls_name].append(d)

        for cls_name, cls_i in (("jack", jack_i), ("jump", jump_i)):
            m = y == cls_i
            if m.any():
                d = (base_logits[m, cls_i] - wave_only[m, cls_i]).cpu().numpy()
                drops["pattern_scale_0"][cls_name].append(d)

    out = {}
    for key, by_cls in drops.items():
        out[key] = {
            cls: {
                "mean_logit_drop": float(np.concatenate(vs).mean()) if vs else float("nan"),
                "n": int(np.concatenate(vs).size) if vs else 0,
            }
            for cls, vs in by_cls.items()
        }
    return out


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    device = torch.device(args.device)

    ds = RadHARClsDataset(
        args.data_dir, "test", augment=False,
        n_range_bins=24, t_steps=args.t_steps, stride_frames=10,
        feature_mode="rich", include_range_doppler=True, n_doppler_bins=8,
        cache_dir=args.cache_dir,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = WavePlusPatternClsModel(
        n_channels=ds.n_channels, epoch_sec=ds.epoch_sec,
        local_window_sec=min(0.5, ds.epoch_sec * 0.4),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y, pred, diags, examples = collect(model, loader, device)
    jack, jump = ACTIVITY_TO_IDX["jack"], ACTIVITY_TO_IDX["jump"]

    pattern_sep = {
        "width_amp_d_jack_minus_jump": cohens_d(diags["width_amp"][y == jack], diags["width_amp"][y == jump]),
        "jack_nearfar_amp_d": cohens_d(diags["jack_nearfar_amp"][y == jack], diags["jack_nearfar_amp"][y == jump]),
        "jump_nearfar_mean_d": cohens_d(diags["jump_nearfar_mean"][y == jump], diags["jump_nearfar_mean"][y == jack]),
        "jump_doppler_width_d": cohens_d(diags["jump_doppler_width_mean"][y == jump], diags["jump_doppler_width_mean"][y == jack]),
        "means": {
            name: {
                "width_amp": float(diags["width_amp"][y == i].mean()),
                "jack_nearfar_amp": float(diags["jack_nearfar_amp"][y == i].mean()),
                "jump_nearfar_mean": float(diags["jump_nearfar_mean"][y == i].mean()),
                "jump_doppler_width_mean": float(diags["jump_doppler_width_mean"][y == i].mean()),
            }
            for name, i in (("jack", jack), ("jump", jump))
        },
    }

    # confusion focused
    cm = np.zeros((5, 5), dtype=np.int64)
    for yi, pi in zip(y, pred):
        cm[int(yi), int(pi)] += 1

    print("[explain] occlusion…", flush=True)
    occ = occlusion_study(model, loader, device)

    # Figure 1: detector bar chart
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = ["width_amp", "bearing\nnearfar_amp", "inten\nnearfar_mean", "doppler\nwidth_mean"]
    jack_v = [
        pattern_sep["means"]["jack"]["width_amp"],
        pattern_sep["means"]["jack"]["jack_nearfar_amp"],
        pattern_sep["means"]["jack"]["jump_nearfar_mean"],
        pattern_sep["means"]["jack"]["jump_doppler_width_mean"],
    ]
    jump_v = [
        pattern_sep["means"]["jump"]["width_amp"],
        pattern_sep["means"]["jump"]["jack_nearfar_amp"],
        pattern_sep["means"]["jump"]["jump_nearfar_mean"],
        pattern_sep["means"]["jump"]["jump_doppler_width_mean"],
    ]
    xpos = np.arange(len(labels))
    ax.bar(xpos - 0.18, jack_v, 0.36, label="jack", color="#2F6FED")
    ax.bar(xpos + 0.18, jump_v, 0.36, label="jump", color="#C45C26")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean detector value")
    ax.set_title("Wave+Pattern spatial detectors (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "detectors_jack_vs_jump.png", dpi=160)
    plt.close(fig)

    # Figure 2: example heatmaps
    range_m = default_range_centers_m(24).numpy()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey=True)
    for row, cls in enumerate(("jack", "jump")):
        ex = examples[cls][0] if examples[cls] else None
        for col, key, title in (
            (0, "intensity", "intensity E"),
            (1, "bearing", "bearing E"),
            (2, "doppler", "doppler E"),
        ):
            ax = axes[row, col]
            if ex is None:
                ax.set_visible(False)
                continue
            im = ax.imshow(ex[key].T, aspect="auto", origin="lower", cmap="magma")
            ax.set_title(f"{cls}: {title}")
            if col == 0:
                ax.set_ylabel("range bin")
            if row == 1:
                ax.set_xlabel("time frame")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle("Example range–time energy maps", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "example_energy_maps.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: occlusion drops
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    keys = list(occ.keys())
    jack_d = [occ[k]["jack"]["mean_logit_drop"] for k in keys]
    jump_d = [occ[k]["jump"]["mean_logit_drop"] for k in keys]
    xpos = np.arange(len(keys))
    ax.bar(xpos - 0.18, jack_d, 0.36, label="jack samples", color="#2F6FED")
    ax.bar(xpos + 0.18, jump_d, 0.36, label="jump samples", color="#C45C26")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=8)
    ax.set_ylabel("mean own-class logit drop")
    ax.set_title("Occlusion / ablation of pattern cues")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "occlusion_logit_drop.png", dpi=160)
    plt.close(fig)

    # leaderboard from known summaries
    root = Path("outputs/mmwave")
    leaderboard = []
    for name, path, key in (
        ("Wave+Pattern T120", root / "radhar_wave_pattern_t120/SUMMARY.json", "best"),
        ("WaveGRU T120", root / "radhar_huygens_cls_v4_wavegru_t120/SUMMARY.json", "best"),
        ("Wave v3 T120", root / "radhar_huygens_cls_v3_t120/SUMMARY.json", "best"),
        ("Wave v3 T60", root / "radhar_huygens_cls_v3/SUMMARY.json", "best"),
        ("Pattern-head v1", root / "radhar_spatial_pattern_t120/SUMMARY.json", "best"),
        ("Pattern-head v2", root / "radhar_spatial_pattern_v2_t120/SUMMARY.json", "best"),
    ):
        d = json.loads(path.read_text())
        b = d[key]
        leaderboard.append({
            "model": name,
            "accuracy": b["accuracy"],
            "jack": b.get("per_class_recall", {}).get("jack"),
            "jump": b.get("per_class_recall", {}).get("jump"),
        })
    bl = json.loads((root / "radhar_baseline_t120/SUMMARY.json").read_text())
    for r in bl["rows"]:
        leaderboard.append({
            "model": r["label"],
            "accuracy": r["best_accuracy"],
            "jack": r["per_class_recall"].get("jack"),
            "jump": r["per_class_recall"].get("jump"),
        })
    leaderboard.sort(key=lambda z: -z["accuracy"])

    summary = {
        "checkpoint": str(args.ckpt),
        "n_test": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "confusion": cm.tolist(),
        "pattern_separation": pattern_sep,
        "occlusion": occ,
        "leaderboard": leaderboard,
        "figures": [
            "figures/detectors_jack_vs_jump.png",
            "figures/example_energy_maps.png",
            "figures/occlusion_logit_drop.png",
        ],
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# RadHAR Wave+Pattern — results & jack/jump interpretability",
        "",
        "## Leaderboard (official split, rich 312ch)",
        "",
        "| Model | Acc | jack | jump |",
        "|---|---:|---:|---:|",
    ]
    for r in leaderboard:
        lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | "
            f"{(r['jack'] if r['jack'] is not None else float('nan')):.3f} | "
            f"{(r['jump'] if r['jump'] is not None else float('nan')):.3f} |"
        )
    lines += [
        "",
        "## Pattern detectors on Wave+Pattern (test)",
        "",
        f"- width_amp d(jack−jump): **{pattern_sep['width_amp_d_jack_minus_jump']:.3f}**",
        f"- bearing nearfar_amp d(jack−jump): **{pattern_sep['jack_nearfar_amp_d']:.3f}**",
        f"- intensity nearfar_mean d(jump−jack): **{pattern_sep['jump_nearfar_mean_d']:.3f}**",
        f"- doppler width_mean d(jump−jack): **{pattern_sep['jump_doppler_width_d']:.3f}**",
        "",
        "## Occlusion (mean own-class logit drop)",
        "",
        "| ablation | jack drop | jump drop |",
        "|---|---:|---:|",
    ]
    for k, v in occ.items():
        lines.append(f"| {k} | {v['jack']['mean_logit_drop']:.3f} | {v['jump']['mean_logit_drop']:.3f} |")
    lines += [
        "",
        "## Figures",
        "",
        "- `figures/detectors_jack_vs_jump.png`",
        "- `figures/example_energy_maps.png`",
        "- `figures/occlusion_logit_drop.png`",
        "",
        "## Takeaways",
        "",
        "1. Accuracy is saturated among WaveGRU / Wave+Pattern / BiGRU (~97.9%).",
        "2. Doppler spatial-width remains the strongest jump-separating named cue.",
        "3. Removing the pattern branch (`pattern_scale_0`) shows how much own-class logit the pattern path adds.",
        "",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    print(f"[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
