# -*- coding: utf-8 -*-
"""v8: residual-embedded α — α = 1 + s·(r̂ − 1), r̂ = |Δp−d/c| / mean.

Unlike v7 (free α + soft TT loss), the TT pattern is hard-wired into α;
only scale s and the local response are learned from prediction.

Claims to test:
  - Prediction: does embedded α beat α≡1 and waveform-shuffle null?
  - P-shuffle null: if we rebuild r̂ from shuffled P, does pred get worse?
  - edge_tt_corr will be high by construction when s>0 — reported but NOT a discovery.

Example:
  PYTHONPATH=. python studies/huygens_deviation/run_stead_huygens_residual_embed_v8.py \\
    --max-events 128 --steps 200 --device cuda \\
    --output-dir outputs/huygens_deviation/residual_embed_v8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eval_phys import edge_alpha_tt_alignment, forward_path_bias
from hnf.huygens_deviation.event_invert import shuffle_picks_null, shuffle_waveforms_null
from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.prior_kernel import HuygensPriorKernel
from hnf.huygens_deviation.rollout import RolloutPredictor
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset
from hnf.huygens_deviation.visualize import save_alpha_npz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--min-stations", type=int, default=5)
    p.add_argument("--max-stations", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=80)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--wave-speed", type=float, default=6.0)
    p.add_argument("--lag-mode", type=str, default="geometry", choices=["geometry", "pick_delta", "hybrid"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/huygens_deviation/residual_embed_v8",
    )
    return p.parse_args()


def residual_hat(
    dist_ij_km: torch.Tensor,
    p_rel_sec: torch.Tensor,
    wave_speed_km_s: float,
) -> torch.Tensor:
    """r̂_ij = |Δp_ij − d_ij/c| / mean, mean≈1; diagonal 0."""
    c = max(float(wave_speed_km_s), 1e-3)
    dp = p_rel_sec.unsqueeze(0) - p_rel_sec.unsqueeze(1)  # [i,j]=p[j]-p[i]
    resid = (dp - dist_ij_km / c).abs()
    n = resid.size(0)
    eye = torch.eye(n, device=resid.device, dtype=torch.bool)
    off = resid[~eye]
    mean = off.mean().clamp_min(1e-6)
    r = resid / mean
    r = r.masked_fill(eye, 0.0)
    return r


class ResidualEmbedModel(nn.Module):
    """α = 1 + softplus(s)·(r̂ − 1), clamped >0; learn s + response."""

    def __init__(self, wave_speed_km_s: float = 6.0, lag_mode: str = "geometry"):
        super().__init__()
        self.wave_speed_km_s = float(wave_speed_km_s)
        self.lag_mode = lag_mode
        self.log_s = nn.Parameter(torch.tensor(0.0))  # softplus(0)≈0.69
        self.prior = HuygensPriorKernel(wave_speed_km_s=wave_speed_km_s)
        self.response = LocalResponse("affine")
        self.rollout = RolloutPredictor(self.prior, self.response)

    def scale(self) -> torch.Tensor:
        return F.softplus(self.log_s)

    def alpha_from_r(self, r_hat: torch.Tensor) -> torch.Tensor:
        s = self.scale()
        # s=0 → α=1; larger s → α tracks residual pattern around 1
        a = 1.0 + s * (r_hat - 1.0)
        n = a.size(0)
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        a = a.clamp_min(1e-3) * (1.0 - eye)
        return a

    def fit(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
        r_hat: torch.Tensor,
        steps: int,
        lr: float,
    ) -> dict:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0)
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        n = x.size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        p_b = p_rel_sec.unsqueeze(0)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        last_mse = float("nan")
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            a2d = self.alpha_from_r(r_hat)
            alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = self.rollout(
                x, alpha, dist, dt, mask, p_rel_sec=p_b, lag_mode=self.lag_mode
            )
            loss = masked_mse(out["pred_next"], out["target_next"], mask)
            loss.backward()
            opt.step()
            last_mse = float(loss.detach().cpu())
        with torch.no_grad():
            a_final = self.alpha_from_r(r_hat)
            alpha = a_final.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
            out = self.rollout(
                x, alpha, dist, dt, mask, p_rel_sec=p_b, lag_mode=self.lag_mode
            )
            mse = float(masked_mse(out["pred_next"], out["target_next"], mask).cpu())
        return {
            "alpha": a_final.detach(),
            "pred_mse": mse,
            "scale": float(self.scale().detach().cpu()),
            "train_mse_last": last_mse,
        }

    @torch.no_grad()
    def eval_alpha(
        self,
        x: torch.Tensor,
        dist_ij_km: torch.Tensor,
        dt_sec: torch.Tensor,
        p_rel_sec: torch.Tensor,
        alpha_2d: torch.Tensor,
    ) -> float:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        dist = dist_ij_km.unsqueeze(0)
        dt = dt_sec.view(1) if dt_sec.ndim == 0 else dt_sec
        n = x.size(1)
        mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        alpha = alpha_2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
        out = self.rollout(
            x,
            alpha,
            dist,
            dt,
            mask,
            p_rel_sec=p_rel_sec.unsqueeze(0),
            lag_mode=self.lag_mode,
        )
        return float(masked_mse(out["pred_next"], out["target_next"], mask).cpu())


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "alpha").mkdir(parents=True, exist_ok=True)

    ds = STEADMultiStationEventDataset(
        args.split,
        min_stations=args.min_stations,
        max_stations=args.max_stations,
        seq_len=args.seq_len,
        max_events=args.max_events,
        seed=args.seed,
    )
    print(f"[v8] events={len(ds)} device={device} lag={args.lag_mode}", flush=True)
    if len(ds) == 0:
        raise SystemExit("No events")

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
        if not torch.isfinite(p).all():
            continue

        r_hat = residual_hat(dist, p, args.wave_speed)
        model = ResidualEmbedModel(args.wave_speed, args.lag_mode).to(device)
        fit = model.fit(x, dist, dt, p, r_hat, steps=args.steps, lr=args.lr)
        alpha = fit["alpha"]

        # α≡1 baseline: same architecture, force scale→0 via frozen ones α + refit response
        model_1 = ResidualEmbedModel(args.wave_speed, args.lag_mode).to(device)
        with torch.no_grad():
            model_1.log_s.fill_(-20.0)  # softplus≈0 ⇒ α≈1
        model_1.log_s.requires_grad_(False)
        fit_1 = model_1.fit(x, dist, dt, p, r_hat, steps=args.steps, lr=args.lr)
        mse_ones = fit_1["pred_mse"]

        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + 17 * i)
        x_w = shuffle_waveforms_null(x, gen=gen)
        model_w = ResidualEmbedModel(args.wave_speed, args.lag_mode).to(device)
        fit_w = model_w.fit(x_w, dist, dt, p, r_hat, steps=args.steps, lr=args.lr)

        gen2 = torch.Generator(device=device)
        gen2.manual_seed(args.seed + 31 * i + 3)
        p_n = shuffle_picks_null(p, gen=gen2)
        r_n = residual_hat(dist, p_n, args.wave_speed)
        model_p = ResidualEmbedModel(args.wave_speed, args.lag_mode).to(device)
        fit_p = model_p.fit(x, dist, dt, p_n, r_n, steps=args.steps, lr=args.lr)

        et = edge_alpha_tt_alignment(alpha, dist, p, wave_speed_km_s=args.wave_speed)
        fwd = forward_path_bias(
            alpha.view(1, n, n, 1),
            dist_src.unsqueeze(0),
            torch.ones(1, n, dtype=torch.bool, device=device),
        )

        row = {
            "source_id": sid,
            "n_stations": n,
            "scale": fit["scale"],
            "pred_mse_embed": fit["pred_mse"],
            "pred_mse_ones": mse_ones,
            "pred_mse_null_wave": fit_w["pred_mse"],
            "pred_mse_null_p_embed": fit_p["pred_mse"],
            "edge_tt_corr": et["edge_tt_corr"],  # tautological if scale>0
            "forward_bias": fwd.get("forward_bias", float("nan")),
            "delta_vs_ones": mse_ones - fit["pred_mse"],
            "delta_vs_null_wave": fit_w["pred_mse"] - fit["pred_mse"],
            "delta_vs_null_p": fit_p["pred_mse"] - fit["pred_mse"],
        }
        rows.append(row)
        save_alpha_npz(
            out_dir / "alpha" / f"{sid}.npz",
            alpha.cpu(),
            sid,
            meta={
                "r_hat": r_hat.cpu().numpy(),
                "p_rel_sec": p.cpu().numpy(),
                "dist_ij_km": dist.cpu().numpy(),
                "scale": np.asarray(fit["scale"]),
                "pred_mse_embed": np.asarray(fit["pred_mse"]),
            },
        )
        print(
            f"[v8] {len(rows)}/{len(ds)} {sid} s={fit['scale']:.3f} "
            f"mse={fit['pred_mse']:.4f} ones={mse_ones:.4f} "
            f"nullW={fit_w['pred_mse']:.4f} nullP={fit_p['pred_mse']:.4f}",
            flush=True,
        )

    def mean_key(k: str) -> float:
        vals = [r[k] for r in rows if np.isfinite(r.get(k, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    def boot_delta(key: str) -> dict:
        vals = [float(r[key]) for r in rows if np.isfinite(r.get(key, float("nan")))]
        if not vals:
            return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
        rng = np.random.default_rng(args.seed + 11)
        boots = []
        for _ in range(args.bootstrap):
            idx = rng.integers(0, len(vals), size=len(vals))
            boots.append(float(np.mean([vals[j] for j in idx])))
        arr = np.asarray(boots)
        return {
            "mean": float(arr.mean()),
            "ci_lo": float(np.quantile(arr, 0.025)),
            "ci_hi": float(np.quantile(arr, 0.975)),
            "p_gt0": float((arr > 0).mean()),
        }

    summary = {
        "n_events": len(rows),
        "scale_mean": mean_key("scale"),
        "pred_mse_embed": mean_key("pred_mse_embed"),
        "pred_mse_ones": mean_key("pred_mse_ones"),
        "pred_mse_null_wave": mean_key("pred_mse_null_wave"),
        "pred_mse_null_p_embed": mean_key("pred_mse_null_p_embed"),
        "edge_tt_corr_mean": mean_key("edge_tt_corr"),
        "forward_bias_mean": mean_key("forward_bias"),
        "boot_vs_ones": boot_delta("delta_vs_ones"),
        "boot_vs_null_wave": boot_delta("delta_vs_null_wave"),
        "boot_vs_null_p": boot_delta("delta_vs_null_p"),
        "args": vars(args),
    }
    gates = {
        "embed_beats_ones": bool(
            summary["pred_mse_embed"] < summary["pred_mse_ones"]
            and summary["boot_vs_ones"]["ci_lo"] > 0
        ),
        "embed_beats_null_wave": bool(
            summary["pred_mse_embed"] < summary["pred_mse_null_wave"]
            and summary["boot_vs_null_wave"]["ci_lo"] > 0
        ),
        "embed_beats_null_p": bool(
            summary["pred_mse_embed"] < summary["pred_mse_null_p_embed"]
            and summary["boot_vs_null_p"]["ci_lo"] > 0
        ),
        "scale_positive": bool(summary["scale_mean"] > 0.05),
    }
    summary["gates"] = gates

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "per_event.json").write_text(json.dumps(rows, indent=2))

    md = [
        "# Residual-embedded α (v8): α = 1 + s·(r̂ − 1)",
        "",
        f"- events: {len(rows)}, steps={args.steps}, lag_mode=`{args.lag_mode}`",
        "- r̂ from |Δp−d/c|; **edge_tt_corr is tautological** if s>0 — not a discovery.",
        "- Real claims: prediction vs α≡1, vs waveform null, vs P-shuffle-rebuilt r̂.",
        "",
        "| model | pred_mse |",
        "|---|---:|",
        f"| residual-embed α | {summary['pred_mse_embed']:.4f} |",
        f"| α ≡ 1 (same response eval) | {summary['pred_mse_ones']:.4f} |",
        f"| null: shuffle waveforms | {summary['pred_mse_null_wave']:.4f} |",
        f"| null: shuffle P → rebuild r̂ | {summary['pred_mse_null_p_embed']:.4f} |",
        "",
        f"- mean scale s = {summary['scale_mean']:.4f}",
        f"- edge_tt_corr (by construction) = {summary['edge_tt_corr_mean']:.4f}",
        f"- forward_bias = {summary['forward_bias_mean']:.4f}",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")
    md += [
        "",
        "## Bootstrap (Δ = baseline_mse − embed_mse; >0 means embed better)",
        "",
        f"- vs ones: {summary['boot_vs_ones']}",
        f"- vs null_wave: {summary['boot_vs_null_wave']}",
        f"- vs null_p: {summary['boot_vs_null_p']}",
        "",
        "## Reading",
        "",
        "- PASS embed_beats_null_p ⇒ classical TT residual pattern helps multi-station envelope prediction.",
        "- FAIL all pred gates ⇒ hard-wiring TT into α does not buy dynamics (TT claim stays dead).",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[v8] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
