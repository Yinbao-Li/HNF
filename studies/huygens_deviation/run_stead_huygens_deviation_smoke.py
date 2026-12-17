# -*- coding: utf-8 -*-
"""Smoke: load a few STEAD multi-station events, one train step, save α."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.losses import total_loss
from hnf.huygens_deviation.model import build_operator
from hnf.huygens_deviation.stead_event_dataset import (
    STEADMultiStationEventDataset,
    collate_pad_events,
)
from hnf.huygens_deviation.visualize import save_alpha_npz


def main() -> None:
    out = Path("outputs/huygens_deviation/smoke")
    out.mkdir(parents=True, exist_ok=True)
    ds = STEADMultiStationEventDataset(
        "train",
        min_stations=5,
        max_stations=8,
        seq_len=80,
        max_events=8,
        seed=0,
        chunks=(2, 3),
    )
    print(f"events={len(ds)}")
    if len(ds) == 0:
        raise SystemExit("No events — check STEAD chunks 2/3")
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_pad_events)
    batch = next(iter(loader))
    model = build_operator("huygens_alpha", alpha_mode="static", hidden=32)
    out_fwd = model(
        batch["x"],
        batch["dist_ij_km"],
        batch["dist_src_km"],
        batch["dt_sec"],
        batch["station_mask"],
        batch.get("xy_km"),
    )
    loss, stats = total_loss(
        out_fwd["pred_next"],
        out_fwd["target_next"],
        out_fwd["alpha"],
        batch["station_mask"],
    )
    loss.backward()
    print("stats", stats)
    # Counterfactual block of farthest edges
    n = int(batch["station_mask"][0].sum())
    d = batch["dist_ij_km"][0, :n, :n]
    block = torch.zeros_like(batch["dist_ij_km"], dtype=torch.bool)
    # zero the single farthest edge for event 0
    flat = d.clone()
    flat.fill_diagonal_(0)
    ij = torch.argmax(flat.reshape(-1)).item()
    i, j = divmod(ij, n)
    block[0, i, j] = True
    block[0, j, i] = True
    cf = model.counterfactual(batch, edge_scale=1.0, context_len=40, horizon=20, block_mask=block)
    print(
        "cf delta rms",
        float(cf["delta"].pow(2).mean().sqrt()),
        "factual",
        tuple(cf["factual"].shape),
    )
    sid = batch["source_id"][0]
    save_alpha_npz(out / f"{sid}.npz", out_fwd["alpha"][0, :n, :n], sid)
    torch.save({"model": model.state_dict(), "stats": stats}, out / "smoke.pt")
    print(f"ok → {out}")


if __name__ == "__main__":
    main()
