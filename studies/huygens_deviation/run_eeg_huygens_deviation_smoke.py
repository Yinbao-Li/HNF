# -*- coding: utf-8 -*-
"""Smoke: one EEG epoch through Huygens α rollout (Phase-2)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.event_invert import EventAlphaInverter, EventInvertConfig
from hnf.huygens_deviation.visualize import save_alpha_npz


def main() -> None:
    out = Path("outputs/huygens_deviation/eeg_phase2_smoke")
    out.mkdir(parents=True, exist_ok=True)
    ds = EEGHuygensWindowDataset(
        data_dir="external_data/eeg_adftd",
        split="val",
        max_epochs=4,
        epoch_sec=2.0,
        seq_len=80,
        synthetic_if_missing=True,
    )
    sample = ds[0]
    n = int(sample["n_stations"])
    device = torch.device("cpu")
    # Effective speed in distance-units / s (scalp_radius metres → ~few samples lag)
    cfg = EventInvertConfig(
        steps=40,
        lr=5e-2,
        alpha_prior=1e-2,
        tt_align=0.0,
        wave_speed_km_s=2.0,
        gamma=2.0,
        lag_mode="geometry",
    )
    inv = EventAlphaInverter(n, cfg).to(device)
    fit = inv.invert_event(
        sample["x"].to(device),
        sample["dist_ij_km"].to(device),
        sample["dt_sec"].to(device),
        sample["p_rel_sec"].to(device),
    )
    alpha = fit["alpha"]
    sid = sample["source_id"]
    save_alpha_npz(out / f"{sid}.npz", alpha.cpu(), sid)
    print(
        f"ok EEG smoke → {out} sid={sid} n={n} mse={fit['pred_mse']:.4f} "
        f"alpha_dev={float((alpha - 1).abs().mean()):.4f}"
    )


if __name__ == "__main__":
    main()
