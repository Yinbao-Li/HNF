# -*- coding: utf-8 -*-
"""EEG Phase-2: per-epoch α inversion under fixed K_H + geometry nulls.

Gates (see docs/huygens_deviation/HUYGENS_DEVIATION_EEG_PHASE2.md):
  - free α vs α≡1 (refit response with frozen α=1 via high prior / ones eval)
  - free α vs channel-shuffle null (waveforms vs fixed electrode geometry)
  - report alpha_dev magnitude (hypothesis: larger room than STEAD)

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_eeg_huygens_deviation_event_invert.py \\
    --max-epochs 128 --steps 200 --device cuda \\
    --output-dir outputs/huygens_deviation/eeg_phase2_invert_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eval_phys import forward_path_bias
from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.event_invert import (
    EventAlphaInverter,
    EventInvertConfig,
    shuffle_waveforms_null,
)
from hnf.huygens_deviation.visualize import save_alpha_npz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-epochs", type=int, default=128)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--alpha-prior", type=float, default=1e-2)
    p.add_argument("--wave-speed", type=float, default=2.0, help="effective prior speed")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--scalp-radius", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/eeg_phase2_invert_v1",
    )
    return p.parse_args()


def fit_ones_baseline(
    n: int,
    cfg: EventInvertConfig,
    x: torch.Tensor,
    dist: torch.Tensor,
    dt: torch.Tensor,
    p: torch.Tensor,
    device: torch.device,
) -> float:
    """Optimize response only with α forced ≈1 via huge prior toward softplus(logit)=1."""
    cfg1 = EventInvertConfig(
        steps=cfg.steps,
        lr=cfg.lr,
        alpha_prior=50.0,  # pin α→1
        tt_align=0.0,
        wave_speed_km_s=cfg.wave_speed_km_s,
        gamma=cfg.gamma,
        lag_mode=cfg.lag_mode,
        init_logit=0.5413,  # softplus⁻¹(1)
    )
    inv = EventAlphaInverter(n, cfg1).to(device)
    with torch.no_grad():
        inv.logit_alpha.fill_(0.5413)
    inv.logit_alpha.requires_grad_(False)
    fit = inv.invert_event(x, dist, dt, p)
    return float(fit["pred_mse"])


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "alpha").mkdir(parents=True, exist_ok=True)

    ds = EEGHuygensWindowDataset(
        data_dir=args.data_dir,
        split=args.split,
        max_epochs=args.max_epochs,
        epoch_sec=args.epoch_sec,
        seq_len=args.seq_len,
        scalp_radius=args.scalp_radius,
        seed=args.seed,
        synthetic_if_missing=True,
    )
    print(f"[eeg-p2] epochs={len(ds)} device={device} c={args.wave_speed} γ={args.gamma}", flush=True)

    cfg = EventInvertConfig(
        steps=args.steps,
        lr=args.lr,
        alpha_prior=args.alpha_prior,
        tt_align=0.0,
        wave_speed_km_s=args.wave_speed,
        gamma=args.gamma,
        lag_mode="geometry",
    )

    rows = []
    for i in range(len(ds)):
        sample = ds[i]
        n = int(sample["n_stations"])
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        dist_src = sample["dist_src_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        sid = sample["source_id"]

        inv = EventAlphaInverter(n, cfg).to(device)
        fit = inv.invert_event(x, dist, dt, p)
        alpha = fit["alpha"]
        mse = float(fit["pred_mse"])
        a_dev = float((alpha - 1.0).abs().mean().cpu())

        mse_ones = fit_ones_baseline(n, cfg, x, dist, dt, p, device)

        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + 17 * i)
        x_w = shuffle_waveforms_null(x, gen=gen)
        inv_w = EventAlphaInverter(n, cfg).to(device)
        fit_w = inv_w.invert_event(x_w, dist, dt, p)
        mse_w = float(fit_w["pred_mse"])

        fwd = forward_path_bias(
            alpha.view(1, n, n, 1),
            dist_src.unsqueeze(0),
            torch.ones(1, n, dtype=torch.bool, device=device),
        )

        row = {
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "clinical_group": sample["clinical_group"],
            "n_channels": n,
            "pred_mse": mse,
            "pred_mse_ones": mse_ones,
            "pred_mse_null_wave": mse_w,
            "alpha_dev": a_dev,
            "forward_bias": fwd.get("forward_bias", float("nan")),
            "delta_vs_ones": mse_ones - mse,
            "delta_vs_null_wave": mse_w - mse,
        }
        rows.append(row)
        save_alpha_npz(
            out_dir / "alpha" / f"{sid}.npz",
            alpha.cpu(),
            sid,
            meta={
                "dist_ij_km": dist.cpu().numpy(),
                "alpha_dev": np.asarray(a_dev),
                "clinical_group": np.asarray(sample["clinical_group"]),
            },
        )
        print(
            f"[eeg-p2] {len(rows)}/{len(ds)} {sid} mse={mse:.4f} ones={mse_ones:.4f} "
            f"nullW={mse_w:.4f} a_dev={a_dev:.3f}",
            flush=True,
        )

    def mean_key(k: str) -> float:
        vals = [r[k] for r in rows if np.isfinite(r.get(k, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    def boot(key: str) -> dict:
        vals = [float(r[key]) for r in rows if np.isfinite(r.get(key, float("nan")))]
        if not vals:
            return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
        rng = np.random.default_rng(args.seed + 7)
        boots = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(args.bootstrap)]
        arr = np.asarray(boots)
        return {
            "mean": float(arr.mean()),
            "ci_lo": float(np.quantile(arr, 0.025)),
            "ci_hi": float(np.quantile(arr, 0.975)),
            "p_gt0": float((arr > 0).mean()),
        }

    summary = {
        "n_epochs": len(rows),
        "pred_mse": mean_key("pred_mse"),
        "pred_mse_ones": mean_key("pred_mse_ones"),
        "pred_mse_null_wave": mean_key("pred_mse_null_wave"),
        "alpha_dev": mean_key("alpha_dev"),
        "forward_bias": mean_key("forward_bias"),
        "boot_vs_ones": boot("delta_vs_ones"),
        "boot_vs_null_wave": boot("delta_vs_null_wave"),
        "args": vars(args),
    }
    gates = {
        "alpha_beats_ones": bool(
            summary["pred_mse"] < summary["pred_mse_ones"]
            and summary["boot_vs_ones"]["ci_lo"] > 0
        ),
        "alpha_beats_null_wave": bool(
            summary["pred_mse"] < summary["pred_mse_null_wave"]
            and summary["boot_vs_null_wave"]["ci_lo"] > 0
        ),
        "alpha_dev_nontrivial": bool(summary["alpha_dev"] > 0.15),
    }
    summary["gates"] = gates

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    md = [
        "# EEG Phase-2 — per-epoch α invert (v1)",
        "",
        f"- epochs: {len(rows)}, steps={args.steps}, wave_speed={args.wave_speed}, gamma={args.gamma}",
        "- Independent of STEAD transfer claims. Gates: vs α≡1, vs channel-shuffle null.",
        "",
        "| set | pred_mse | alpha_dev |",
        "|---|---:|---:|",
        f"| free α | {summary['pred_mse']:.4f} | {summary['alpha_dev']:.4f} |",
        f"| α≡1 (response fit) | {summary['pred_mse_ones']:.4f} | — |",
        f"| null channel-shuffle | {summary['pred_mse_null_wave']:.4f} | — |",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        f"- boot vs ones: {summary['boot_vs_ones']}",
        f"- boot vs null_wave: {summary['boot_vs_null_wave']}",
        "",
        "PASS both pred gates + nontrivial α_dev ⇒ supports larger-α-room hypothesis on this prior.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[eeg-p2] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
