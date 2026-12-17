# -*- coding: utf-8 -*-
"""Per-channel Huygens probe: HC-only self-supervised fit → freeze → θ maps.

Protocol: ``docs/eeg/EEG_PER_CHANNEL_HUYGENS_PROTOCOL.md``

The front-end never sees diagnosis labels. It is fit on HC subjects only with a
masked-reconstruction objective, frozen, then applied to all subjects. Group
comparison happens downstream on the frozen θ maps.

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_per_channel_huygens_probe.py \\
    --band alpha --epochs-per-subject 4 --seeds 42,43,44 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.eeg_dataset import STANDARD_10_20
from hnf.eeg_geometry import REGION_CHANNELS
from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_per_channel import (
    THETA_FEATURES,
    PerChannelHuygensFrontEnd,
    extract_theta,
    masked_reconstruction_loss,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--band", type=str, default="", help="delta|theta|alpha|beta or empty")
    p.add_argument("--epochs-per-subject", type=int, default=4)
    p.add_argument("--epoch-sec", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--sample-rate", type=int, default=128)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--n-blocks", type=int, default=2)
    p.add_argument("--local-window-sec", type=float, default=0.25)
    p.add_argument("--wave-speed", type=float, default=1.0)
    p.add_argument("--fit-steps", type=int, default=600)
    p.add_argument("--fit-batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--mask-frac", type=float, default=0.25)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", type=str, default="")
    return p.parse_args()


def _balanced_indices(ds: EEGHuygensWindowDataset, k: int, seed: int) -> list[int]:
    by: dict[str, list[int]] = defaultdict(list)
    for local_i, base_i in enumerate(ds._indices):
        by[str(ds.base[base_i]["subject_id"])].append(local_i)
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for sid in sorted(by):
        opts = by[sid]
        out.extend(opts if len(opts) <= k else rng.choice(opts, size=k, replace=False).tolist())
    return sorted(out)


def _collect(args: argparse.Namespace, seed: int) -> list[dict]:
    samples: list[dict] = []
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        ds = EEGHuygensWindowDataset(
            data_dir=args.data_dir,
            split=split,
            max_epochs=None,
            epoch_sec=args.epoch_sec,
            seq_len=args.seq_len,
            sample_rate=args.sample_rate,
            band=args.band or None,
            seed=seed,
            synthetic_if_missing=False,
        )
        for i in _balanced_indices(ds, args.epochs_per_subject, seed + len(split)):
            s = ds[i]
            if s["source_id"] in seen:
                continue
            seen.add(s["source_id"])
            samples.append(s)
    return samples


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Per-channel z-score so the front-end sees shape, not amplitude."""
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return (x - mu) / sd


def fit_hc_only(
    args: argparse.Namespace,
    samples: list[dict],
    seed: int,
    device: torch.device,
) -> PerChannelHuygensFrontEnd:
    hc = [s for s in samples if s["clinical_group"] == "HC"]
    if not hc:
        raise RuntimeError("No HC epochs available for front-end fitting")
    model = PerChannelHuygensFrontEnd(
        dim=args.dim,
        sample_rate=args.sample_rate,
        n_blocks=args.n_blocks,
        wave_speed=args.wave_speed,
        local_window_sec=args.local_window_sec,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model.train()
    for step in range(int(args.fit_steps)):
        pick = rng.choice(len(hc), size=min(args.fit_batch, len(hc)), replace=False)
        batch = torch.cat([_normalize(hc[i]["x"]) for i in pick], dim=0).to(device)
        loss, _ = masked_reconstruction_loss(
            model, batch, mask_frac=args.mask_frac, generator=gen
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(f"[per-chan] seed={seed} fit {step+1}/{args.fit_steps} loss={loss.item():.5f}", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def run_seed(args: argparse.Namespace, seed: int, device: torch.device, out_dir: Path) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    samples = _collect(args, seed)
    n_hc = sum(1 for s in samples if s["clinical_group"] == "HC")
    print(
        f"[per-chan] seed={seed} epochs={len(samples)} "
        f"subjects={len({s['subject_id'] for s in samples})} HC_epochs={n_hc}",
        flush=True,
    )

    model = fit_hc_only(args, samples, seed, device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 999)
    names = list(STANDARD_10_20)
    rows = []
    for i, s in enumerate(samples):
        x = _normalize(s["x"]).to(device)
        theta = extract_theta(model, x, mask_frac=args.mask_frac, generator=gen).cpu().numpy()
        row = {
            "source_id": s["source_id"],
            "subject_id": s["subject_id"],
            "clinical_group": s["clinical_group"],
            "seed": seed,
            "band": args.band or "broadband",
        }
        for fi, feat in enumerate(THETA_FEATURES):
            col = theta[:, fi]
            row[f"{feat}_mean"] = float(np.mean(col))
            for region, chans in REGION_CHANNELS.items():
                idx = [names.index(c) for c in chans if c in names]
                row[f"{feat}_{region}"] = float(np.mean(col[idx]))
            fr = np.mean(col[[names.index(c) for c in REGION_CHANNELS["frontal"]]])
            po = np.mean(col[[names.index(c) for c in REGION_CHANNELS["posterior"]]])
            row[f"{feat}_front_post"] = float(fr - po)
        rows.append(row)
        if (i + 1) % 50 == 0 or i + 1 == len(samples):
            print(f"[per-chan] seed={seed} theta {i+1}/{len(samples)}", flush=True)

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    torch.save(model.state_dict(), seed_dir / "frontend.pt")
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    band_tag = args.band or "broadband"
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("outputs/huygens_per_channel") / f"eeg_per_channel_{band_tag}_v1"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "PROTOCOL.json").write_text(
        json.dumps(
            {
                "question": "Does the spatial distribution of frozen per-channel Huygens parameters differ across HC/AD/FTD?",
                "front_end": "per-electrode temporal light cone (r <= c·Δt), shared weights",
                "objective": "masked reconstruction, HC subjects only",
                "labels_seen_by_front_end": False,
                "theta_features": list(THETA_FEATURES),
                "band": band_tag,
                "input": "per-channel z-scored envelope",
            },
            indent=2,
        )
    )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_rows = []
    for s in seeds:
        all_rows.extend(run_seed(args, s, device, out_dir))
    (out_dir / "per_epoch_pooled.json").write_text(json.dumps(all_rows, indent=2))
    print(f"[per-chan] done → {out_dir}")


if __name__ == "__main__":
    main()
