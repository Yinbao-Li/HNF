#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Label an external 60 s 3C panel with the frozen run-28 facies ceilings.

Uses the *same* DEFAULT_THRESH / ceiling_report thresholds as SoCal and Cascadia.
Does not retune anything to Türkiye maps.

Example
-------
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python studies/medium_probes/label_turkey2023_shape.py \\
    --panel-dir data/turkey2023_ko \\
    --output-dir outputs/shape_labels_expanded/turkey2023 \\
    --device cuda --batch-size 24
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.causal_chain import CausalObservables, causal_chain_features, has_valid_chain
from common.analyze_stead_picking import load_model
from common.expand_shape_labels_regional import (
    DEFAULT_THRESH,
    _load_thresholds,
    _lstsq,
    observables_from_batch,
)
from common.interpretable_ceiling import assign_shape


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Label Türkiye 2023 panel with frozen ceilings")
    p.add_argument("--panel-dir", default="data/turkey2023_ko")
    p.add_argument("--checkpoint", default="outputs/run28/28_ms_fresnel_phys_50ep_local/best.pt")
    p.add_argument(
        "--thresholds-json",
        default="outputs/interpretable_physics_best/ceiling/ceiling_report.json",
    )
    p.add_argument("--output-dir", default="outputs/shape_labels_expanded/turkey2023")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=800)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


class ExternalPanelDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, h5_path: Path, seq_len: int):
        self.rows = rows.reset_index(drop=True)
        self.h5_path = h5_path
        self.seq_len = seq_len
        self._h5 = None

    def __len__(self) -> int:
        return len(self.rows)

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getitem__(self, idx: int) -> dict:
        r = self.rows.iloc[idx]
        name = str(r["trace_name"])
        waveform = np.asarray(self._file()["data"][name][()], dtype=np.float32)  # T,3
        x = torch.from_numpy(waveform).transpose(0, 1)  # 3,T
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std
        x = F.interpolate(x.unsqueeze(0), size=self.seq_len, mode="linear", align_corners=False).squeeze(0)
        x = x.transpose(0, 1)  # T,3
        t = torch.linspace(0.0, 60.0, self.seq_len, dtype=torch.float32).unsqueeze(-1)
        return {"x": x, "t": t, "idx": torch.tensor(idx, dtype=torch.int64)}

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


def main() -> None:
    args = parse_args()
    panel_dir = Path(args.panel_dir)
    meta = panel_dir / "panel_downloaded.csv"
    if not meta.is_file():
        meta = panel_dir / "panel_selection.csv"
    h5_path = panel_dir / "waveforms.hdf5"
    if not meta.is_file() or not h5_path.is_file():
        raise SystemExit(f"missing panel files under {panel_dir}")

    df_meta = pd.read_csv(meta)
    if "status" in df_meta.columns:
        df_meta = df_meta[df_meta["status"].isin(["ok", "cached"])].copy()
    # keep only keys present in HDF5
    with h5py.File(h5_path, "r") as h5:
        keys = set(h5["data"].keys())
    df_meta = df_meta[df_meta["trace_name"].astype(str).isin(keys)].reset_index(drop=True)
    print(f"[label] traces with waveforms={len(df_meta)} sites={df_meta['site'].nunique()}", flush=True)

    thr = _load_thresholds(Path(args.thresholds_json))
    for k, v in DEFAULT_THRESH.items():
        thr.setdefault(k, v)
    print(f"[label] frozen thresholds={thr}", flush=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    model, _ = load_model(Path(args.checkpoint), device)
    model.eval()

    ds = ExternalPanelDataset(df_meta, h5_path, args.seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["x"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            out = model(x, t)
            idxs = batch["idx"].cpu().numpy().tolist()
            for j, idx in enumerate(idxs):
                obs = observables_from_batch(
                    out, x, j, window_sec=60.0, pick_threshold=args.pick_threshold
                )
                if not has_valid_chain(obs):
                    continue
                feat = causal_chain_features(obs)
                r = df_meta.iloc[int(idx)]
                rows.append(
                    {
                        "trace_name": str(r["trace_name"]),
                        "mag": float(r["mag"]) if pd.notna(r["mag"]) else float("nan"),
                        "mag_type": str(r.get("mag_type", "")),
                        "src_lat": float(r["src_lat"]),
                        "src_lon": float(r["src_lon"]),
                        "rcv_lat": float(r["rcv_lat"]),
                        "rcv_lon": float(r["rcv_lon"]),
                        "depth_km": float(r["depth_km"]) if pd.notna(r["depth_km"]) else float("nan"),
                        "dist_km": float(r["dist_km"]),
                        "snr_db": float("nan"),
                        "network": str(r["network"]),
                        "station": str(r["station"]),
                        "site": str(r["site"]),
                        "fixed_station": True,
                        "chunk": -1,
                        "t": str(r["origin_time"]),
                        "year": int(pd.Timestamp(r["origin_time"]).year),
                        "ps_gap": float(obs.ps_gap_sec),
                        "coda_slope": float(feat["coda_slope"]),
                        "onset_sharp": float(feat["onset_sharp"]),
                        "n_rho_peaks": float(feat["n_rho_peaks"]),
                        "det": float(obs.det),
                    }
                )
            if (bi + 1) % 20 == 0:
                rate = len(rows) / max(time.time() - t0, 1e-6)
                print(f"[label] batch {bi+1}/{len(loader)} kept={len(rows)} ({rate:.1f} tr/s)", flush=True)

    ds.close()
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no valid causal chains — check waveform windows / picks")

    df["shape"] = df.apply(
        lambda r: assign_shape(
            r,
            peak_thr=thr["peak_thr"],
            coda_fast=thr["coda_fast"],
            coda_slow=thr["coda_slow"],
            onset_hi=thr["onset_hi"],
            onset_lo=thr["onset_lo"],
        ),
        axis=1,
    )

    ok = df["coda_slope"].notna() & df["dist_km"].notna() & (df["dist_km"] > 0)
    ld = np.log10(df.loc[ok, "dist_km"].to_numpy(float) + 1.0)
    cs = df.loc[ok, "coda_slope"].to_numpy(float)
    A = np.column_stack([ld, np.ones(len(ld))])
    coef = _lstsq(A, cs)
    df["coda_path_residual"] = np.nan
    df.loc[ok, "coda_path_residual"] = cs - A @ coef
    df["log_d"] = np.log10(df["dist_km"].to_numpy(float) + 1.0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "traces_labeled.csv"
    df.to_csv(out_csv, index=False)
    summary = {
        "region": "turkey2023",
        "n_kept": int(len(df)),
        "n_fixed": int(df["fixed_station"].sum()),
        "n_sites": int(df["site"].nunique()),
        "shape_counts": df["shape"].value_counts().to_dict(),
        "thresholds": thr,
        "beta_reg_coef_logd_intercept": [float(coef[0]), float(coef[1])],
        "elapsed_sec": round(time.time() - t0, 1),
        "checkpoint": str(args.checkpoint),
        "note": "ceilings frozen from SoCal/Cascadia; not retuned on Türkiye",
    }
    (out_dir / "label_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[label] wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
