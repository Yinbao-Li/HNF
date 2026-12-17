#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Time-shift equivariance test on the STEAD test set (c2f checkpoints vs EQT / PhaseNet).

STEAD places ~98 % of P arrivals at 4–10 s. We shift every trace by Δ seconds and shift the
labels with it; a picker that reads the waveform (not the window position) should keep its F1.
  Δ > 0: prepend Δ s built by tiling the trace's own first 2 s (pre-event noise), crop the end.
  Δ < 0: crop the start, append by tiling the last 2 s.
Arrivals that leave [0.5 s, 59.5 s] are marked invalid (events without a valid P are dropped).
Same threshold for all models (th 0.3, det 0.5); c2f uses the hard det gate.

  python common/eval_shift_invariance.py --c2f v4full=outputs/stead_c2f_750_v4full/best.pt,v5=outputs/stead_c2f_750_v5/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for sub in ("", "common"):
    if str(_REPO / sub) not in sys.path:
        sys.path.insert(0, str(_REPO / sub))

from hnf.shift_aug import shift_with_noise  # noqa: E402
from hnf.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from common.sb_baselines_obs import normalize_wave  # noqa: E402
from common.sb_baselines_stead import _load_raw_stead, load_sb  # noqa: E402
from common.sweep_seisbench_threshold import MODEL_MAP, metrics_at  # noqa: E402
from common.sweep_stead_c2f_threshold import load_model  # noqa: E402

T = 6000
PAD_SRC = 200


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--c2f", default="v4full=outputs/stead_c2f_750_v4full/best.pt,v5=outputs/stead_c2f_750_v5/best.pt")
    p.add_argument("--seisbench", default="eqt,phasenet")
    p.add_argument("--sbc", default="", help="name=ckpt,... from common/train_sb_stead_aug.py")
    p.add_argument("--shifts", default="-2,0,5,10,20,30,40")
    p.add_argument("--n-events", type=int, default=5000)
    p.add_argument("--n-noise", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pad-mode", default="noise", choices=["noise", "tile"],
                   help="noise: real STEAD noise trace scaled to the replaced edge; tile: repeat the edge")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--tolerances", default="0.1,0.5")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("outputs/paper_stead_final_compare/shift_invariance.json"))
    return p.parse_args()


def shift_wave(w: np.ndarray, d: int, noise: np.ndarray | None = None) -> np.ndarray:
    return shift_with_noise(w, d, noise)


def build_shifted(raw, d, noise_bank=None):
    waves, y = [], {"p_idx": [], "s_idx": [], "p_valid": [], "s_valid": [], "is_event": []}
    lo, hi = 50, T - 50
    for i, s in enumerate(raw):
        p_ok = s["p_valid"] and lo <= s["p_idx"] + d <= hi
        if s["is_event"] and not p_ok:
            continue
        s_ok = s["s_valid"] and lo <= s["s_idx"] + d <= hi
        noise = None if noise_bank is None else noise_bank[i % len(noise_bank)]
        waves.append(shift_wave(s["wave"], d, noise))
        y["p_idx"].append(s["p_idx"] + d if p_ok else 0)
        y["s_idx"].append(s["s_idx"] + d if s_ok else 0)
        y["p_valid"].append(bool(p_ok))
        y["s_valid"].append(bool(s_ok))
        y["is_event"].append(bool(s["is_event"]))
    return np.stack(waves), {k: torch.tensor(v) for k, v in y.items()}


@torch.no_grad()
def run_c2f(model, waves, device, bs, det_th):
    dets, ps, ss = [], [], []
    for a in range(0, len(waves), bs):
        x = torch.from_numpy(waves[a:a + bs]).to(device)
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = x.transpose(1, 2).contiguous()
        t = torch.linspace(0.0, 60.0, T, device=device).view(1, T, 1).expand(x.size(0), -1, -1)
        out = model(x, t)
        det = torch.sigmoid(out["det"].float())
        gate = (det >= det_th).float().unsqueeze(-1)
        dets.append(det.cpu())
        ps.append((torch.sigmoid(out["p"].float()) * gate).half().cpu())
        ss.append((torch.sigmoid(out["s"].float()) * gate).half().cpu())
    return torch.cat(dets), torch.cat(ps), torch.cat(ss)


def load_sbc(path, device):
    """SeisBench architecture trained by common/train_sb_stead_aug.py → (kind, model)."""
    from common.train_sb_stead_aug import build

    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build(ck["model_name"])
    model.load_state_dict(ck["state_dict"])
    return ck["model_name"], model.to(device).eval()


@torch.no_grad()
def run_sbc(model, kind, waves, device, bs):
    """Same input preprocessing as run_c2f (ENZ, per-channel demean/std)."""
    dets, ps, ss = [], [], []
    for a in range(0, len(waves), bs):
        x = torch.from_numpy(waves[a:a + bs]).to(device)
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
        out = model(x)
        if kind == "eqt":
            det, p, s = (t.squeeze(1) if t.dim() == 3 else t for t in out)
            dets.append(det.amax(-1).float().cpu())
        else:
            p, s = out[:, 1], out[:, 2]
        ps.append(p.half().cpu())
        ss.append(s.half().cpu())
    return (torch.cat(dets) if dets else None), torch.cat(ps), torch.cat(ss)


@torch.no_grad()
def run_sb(model, kind, waves, device, bs):
    """waves (B, 3, T) in ENZ order; SeisBench pretrained weights expect ZNE."""
    labels = "".join(getattr(model, "labels", "PSN") or "PSN").upper()
    dets, ps, ss = [], [], []
    for a in range(0, len(waves), bs):
        x = torch.from_numpy(np.stack([normalize_wave(w[::-1], "peak") for w in waves[a:a + bs]])).to(device)
        out = model(x)
        if kind == "eqt":
            det, p, s = (t.squeeze(1) if t.dim() == 3 else t for t in out)
            dets.append(det.amax(-1).float().cpu())
        elif labels.startswith("NP"):
            p, s = out[:, 1], out[:, 2]
        else:
            p, s = out[:, 0], out[:, 1]
        ps.append(p.half().cpu())
        ss.append(s.half().cpu())
    return (torch.cat(dets) if dets else None), torch.cat(ps), torch.cat(ss)


def main():
    args = parse_args()
    device = torch.device(args.device)
    shifts = [float(x) for x in args.shifts.split(",")]
    tols = [float(x) for x in args.tolerances.split(",")]

    ds = STEADPickingDataset("test", seq_len=T, load_geometry=False)
    ev = np.asarray(ds.refs.is_event) == 1
    rng = np.random.default_rng(args.seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(ev), args.n_events, replace=False),
                          rng.choice(np.flatnonzero(~ev), args.n_noise, replace=False)])
    raw = [_load_raw_stead(ds, int(i)) for i in idx]
    noise_bank = None
    if args.pad_mode == "noise":
        pool = np.setdiff1d(np.flatnonzero(~ev), idx)
        noise_bank = [_load_raw_stead(ds, int(i))["wave"] for i in rng.choice(pool, 500, replace=False)]
    print(f"[shift] loaded {len(raw)} traces, pad={args.pad_mode}", flush=True)

    models = {}
    for spec in [s for s in args.c2f.split(",") if s]:
        name, path = spec.split("=")
        models[name] = ("c2f", load_model(Path(path), device)[0])
    for spec in [s for s in args.sbc.split(",") if s]:
        name, path = spec.split("=")
        kind, m = load_sbc(Path(path), device)
        models[name] = ("sbc:" + kind, m)
    for key in [s for s in args.seisbench.split(",") if s]:
        label, cls, weights, kind = MODEL_MAP[key]
        models[label] = (kind, load_sb(cls, weights).to(device).eval())

    report = {"shifts": shifts, "tolerances": tols, "n_events": args.n_events, "n_noise": args.n_noise,
              "results": {m: {} for m in models}}
    for sh in shifts:
        waves, y = build_shifted(raw, int(round(sh * 100)), noise_bank)
        n_ev = int(y["is_event"].sum())
        for name, (kind, model) in models.items():
            if kind == "c2f":
                det, p, s = run_c2f(model, waves, device, args.batch_size, args.det_threshold)
                mk = "eqt"
            elif kind.startswith("sbc:"):
                mk = kind[4:]
                det, p, s = run_sbc(model, mk, waves, device, args.batch_size)
            else:
                det, p, s = run_sb(model, kind, waves, device, args.batch_size)
                mk = kind
            row = {}
            for tol in tols:
                m = metrics_at(det, p, s, y, mk, args.pick_threshold, args.det_threshold,
                               max(1, int(round(tol * 100))), device)
                row[f"{tol:g}"] = {k: m[k] for k in ("det_f1", "p_f1", "s_f1", "p_mae_sec", "s_mae_sec")}
            row["n_events"] = n_ev
            report["results"][name][f"{sh:g}"] = row
            r5, r1 = row[f"{tols[-1]:g}"], row[f"{tols[0]:g}"]
            print(f"  shift={sh:+5.1f}s {name:16s} n_ev={n_ev:5d} det={r5['det_f1']:.4f} "
                  f"tol{tols[-1]:g} P={r5['p_f1']:.4f} S={r5['s_f1']:.4f}  tol{tols[0]:g} P={r1['p_f1']:.4f} S={r1['s_f1']:.4f}",
                  flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
    print(f"[done] → {args.output}", flush=True)


if __name__ == "__main__":
    main()
