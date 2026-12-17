# -*- coding: utf-8 -*-
"""EEG external baselines vs Propagation-Dynamics instantaneous+α (matched budget).

Baselines (all lag≡0 unless noted):
  local_only       — no coupling (w_nb=0; learn w_self)
  uniform          — uniform all-to-all amp, α≡1
  fc_corr          — |Pearson| functional connectivity amp, α≡1
  free_adj         — learn unconstrained Softplus adjacency (no geometry)
  inst_ones        — instantaneous geometric prior, α≡1
  inst_alpha       — instantaneous prior + distance-structured α  (ours)
  wave_alpha       — wave prior + distance α (dispreferred regime control)

Primary claim gate: inst_alpha beats local_only, uniform, fc_corr, free_adj,
and inst_ones on subject-bootstrap ΔMSE.

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_baseline_ablation.py \\
    --max-epochs 128 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/propagation_dynamics/eeg_baseline_ablation_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.huygens_deviation.eeg_window_dataset import EEGHuygensWindowDataset
from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.rollout import RolloutPredictor
from hnf.propagation_dynamics.priors import _mask_amp
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="external_data/eeg_adftd")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--max-epochs", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--shared-steps", type=int, default=300)
    p.add_argument("--shared-pool", type=int, default=32)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/propagation_dynamics/eeg_baseline_ablation_v1",
    )
    return p.parse_args()


def subject_boot(rows: list[dict], key: str, seed: int, n_boot: int) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get(key, float("nan"))):
            by[str(r["subject_id"])].append(float(r[key]))
    subjects = sorted(by.keys())
    if not subjects:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
    sm = {s: float(np.mean(by[s])) for s in subjects}
    rng = np.random.default_rng(seed)
    boots = [
        float(np.mean([sm[s] for s in rng.choice(subjects, size=len(subjects), replace=True)]))
        for _ in range(n_boot)
    ]
    arr = np.asarray(boots)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "p_gt0": float((arr > 0).mean()),
        "n_subjects": len(subjects),
    }


class FixedMatrixPrior(nn.Module):
    """Returns a fixed amp matrix (broadcast over batch) and zero lag."""

    def __init__(self, amp_2d: torch.Tensor):
        super().__init__()
        self.register_buffer("amp0", amp_2d.detach().float())

    def forward(self, dist_ij_km, dt_sec, station_mask=None, p_rel_sec=None, lag_mode="geometry"):
        del dt_sec, p_rel_sec, lag_mode
        amp = self.amp0
        if dist_ij_km.ndim == 3:
            amp = amp.unsqueeze(0).expand(dist_ij_km.size(0), -1, -1)
        amp = _mask_amp(amp, station_mask, self_loop=False)
        lag = torch.zeros_like(dist_ij_km, dtype=torch.long)
        return amp, lag


def _pred_loss(rollout, x, alpha, dist, dt, mask, p, horizon, context_frac=0.5, w_next=0.5):
    out = rollout(
        x,
        alpha,
        dist,
        dt,
        mask,
        p_rel_sec=p,
        lag_mode="geometry",
        context_len=max(1, int(x.size(-1) * context_frac)) if horizon > 0 else None,
        horizon=horizon if horizon > 0 else None,
    )
    loss = masked_mse(out["pred_next"], out["target_next"], mask)
    if horizon > 0 and "rollout" in out and out["rollout"].numel() > 0:
        ctx = max(1, int(x.size(-1) * context_frac))
        h = out["rollout"].size(-1)
        roll_l = masked_mse(out["rollout"], x[:, :, ctx : ctx + h], mask)
        loss = w_next * loss + (1.0 - w_next) * roll_l
    return loss


def corr_amp_from_x(x: torch.Tensor) -> torch.Tensor:
    """|corr| FC, column-normalized. x: (C,T)."""
    c = x.size(0)
    # corrcoef needs centered rows
    xc = x - x.mean(dim=-1, keepdim=True)
    cov = xc @ xc.T / max(x.size(-1) - 1, 1)
    std = xc.std(dim=-1, keepdim=True).clamp_min(1e-6)
    corr = cov / (std @ std.T)
    amp = corr.abs()
    amp.fill_diagonal_(0.0)
    col = amp.sum(dim=0, keepdim=True).clamp_min(1e-6)
    amp = amp / col
    return amp


def uniform_amp(n: int, device) -> torch.Tensor:
    a = torch.ones(n, n, device=device)
    a.fill_diagonal_(0.0)
    col = a.sum(dim=0, keepdim=True).clamp_min(1e-6)
    return a / col


def ones_alpha(n, device):
    a = torch.ones(n, n, device=device)
    a.fill_diagonal_(0.0)
    return a


def fit_local_only(x, dist, dt, p, steps, lr, horizon, device):
    """No coupling: amp=0, learn w_self (+bias)."""
    n = x.size(0) if x.ndim == 2 else x.size(1)
    xx = x.unsqueeze(0) if x.ndim == 2 else x
    prior = FixedMatrixPrior(torch.zeros(n, n, device=device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_nb.fill_(0.0)
        resp.w_self.fill_(0.5)
    resp.w_nb.requires_grad_(False)
    roll = RolloutPredictor(prior, resp)
    opt = torch.optim.Adam([resp.w_self, resp.bias], lr=lr)
    dist_b = dist.unsqueeze(0)
    dt_b = dt.view(1) if dt.ndim == 0 else dt
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(_pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).cpu())


def fit_fixed_amp(x, dist, dt, p, amp2d, steps, lr, horizon, device, freeze_self=True):
    n = x.size(0) if x.ndim == 2 else x.size(1)
    xx = x.unsqueeze(0) if x.ndim == 2 else x
    prior = FixedMatrixPrior(amp2d.to(device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_self.fill_(0.0 if freeze_self else 0.5)
        resp.w_nb.fill_(1.0)
    if freeze_self:
        resp.w_self.requires_grad_(False)
    roll = RolloutPredictor(prior, resp)
    params = [q for q in resp.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    dist_b = dist.unsqueeze(0)
    dt_b = dt.view(1) if dt.ndim == 0 else dt
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon)
        loss.backward()
        opt.step()
    with torch.no_grad():
        resp.w_nb.clamp_(0.05, 3.0)
        return float(_pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).cpu())


def fit_free_adj(x, dist, dt, p, steps, lr, horizon, device):
    n = x.size(0) if x.ndim == 2 else x.size(1)
    xx = x.unsqueeze(0) if x.ndim == 2 else x
    logit = nn.Parameter(torch.full((n, n), 0.0, device=device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_self.fill_(0.0)
        resp.w_nb.fill_(1.0)
    resp.w_self.requires_grad_(False)

    class _Prior(nn.Module):
        def forward(self, dist_ij_km, dt_sec, station_mask=None, p_rel_sec=None, lag_mode="geometry"):
            del dt_sec, p_rel_sec, lag_mode
            a = F.softplus(logit)
            a = a * (1.0 - torch.eye(n, device=a.device, dtype=a.dtype))
            col = a.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            a = a / col
            if dist_ij_km.ndim == 3:
                a = a.unsqueeze(0).expand(dist_ij_km.size(0), -1, -1)
            return a, torch.zeros_like(dist_ij_km, dtype=torch.long)

    prior = _Prior()
    roll = RolloutPredictor(prior, resp)
    opt = torch.optim.Adam([logit, resp.w_nb, resp.bias], lr=lr)
    dist_b = dist.unsqueeze(0)
    dt_b = dt.view(1) if dt.ndim == 0 else dt
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon)
        loss.backward()
        opt.step()
    with torch.no_grad():
        resp.w_nb.clamp_(0.05, 3.0)
        return float(_pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).cpu())


def fit_inst_alpha(x, dist, dt, p, cfg, resp_state, device):
    inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
    inv.load_response({k: v.to(device) for k, v in resp_state.items()})
    return float(inv.invert_event(x, dist, dt, p)["pred_mse"])


def fit_wave_alpha(x, dist, dt, p, cfg, resp_state, device):
    inv = RegimeDistanceInverter("wave", cfg).to(device)
    inv.load_response({k: v.to(device) for k, v in resp_state.items()})
    return float(inv.invert_event(x, dist, dt, p)["pred_mse"])


def fit_inst_ones(x, dist, dt, p, cfg, resp_state, device):
    inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
    inv.load_response({k: v.to(device) for k, v in resp_state.items()})
    with torch.no_grad():
        inv.b0.fill_(0.5413)
        inv.b1.zero_()
        inv.b2.zero_()
        n = x.size(0) if x.ndim == 2 else x.size(1)
        xx = x.unsqueeze(0) if x.ndim == 2 else x
        a2d = inv.alpha_matrix(dist)
        alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
        mask = torch.ones(1, n, dtype=torch.bool, device=device)
        return float(
            inv._pred_loss(
                xx,
                alpha,
                dist.unsqueeze(0),
                dt.view(1) if dt.ndim == 0 else dt,
                mask,
                p.unsqueeze(0),
            ).cpu()
        )


def run_seed(args, seed, device, out_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = EEGHuygensWindowDataset(
        data_dir=args.data_dir,
        split=args.split,
        max_epochs=args.max_epochs,
        seed=seed,
        epoch_sec=2.0,
        seq_len=80,
        synthetic_if_missing=True,
    )
    cfg = RegimeInvertConfig(
        steps=args.steps,
        lr=5e-2,
        alpha_prior=1e-2,
        freeze_self=True,
        freeze_response=True,
        horizon=args.horizon,
        gamma=2.0,
        wave_speed=2.0,
    )
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    print(f"[baseline] seed={seed} shared-fit inst/wave…", flush=True)
    shared_i = fit_shared_response(pool, "instantaneous", cfg, device, steps=args.shared_steps)
    shared_w = fit_shared_response(pool, "wave", cfg, device, steps=args.shared_steps)

    rows = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        n = int(sample["n_stations"])
        sid = sample["source_id"]

        mse = {}
        mse["local_only"] = fit_local_only(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
        mse["uniform"] = fit_fixed_amp(
            x, dist, dt, p, uniform_amp(n, device), args.steps, 5e-2, args.horizon, device
        )
        mse["fc_corr"] = fit_fixed_amp(
            x, dist, dt, p, corr_amp_from_x(x), args.steps, 5e-2, args.horizon, device
        )
        mse["free_adj"] = fit_free_adj(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
        mse["inst_ones"] = fit_inst_ones(x, dist, dt, p, cfg, shared_i["state_dict"], device)
        mse["inst_alpha"] = fit_inst_alpha(x, dist, dt, p, cfg, shared_i["state_dict"], device)
        mse["wave_alpha"] = fit_wave_alpha(x, dist, dt, p, cfg, shared_w["state_dict"], device)

        row = {
            "seed": seed,
            "source_id": sid,
            "subject_id": sample["subject_id"],
            **{f"mse_{k}": float(v) for k, v in mse.items()},
            **{
                f"delta_vs_{k}": float(v - mse["inst_alpha"])
                for k, v in mse.items()
                if k != "inst_alpha"
            },
        }
        rows.append(row)
        print(
            f"[baseline] s{seed} {len(rows)}/{len(ds)} {sid} "
            f"ours={mse['inst_alpha']:.4f} free={mse['free_adj']:.4f} "
            f"fc={mse['fc_corr']:.4f} local={mse['local_only']:.4f}",
            flush=True,
        )

    summary = {"seed": seed, "n": len(rows)}
    for k in ["local_only", "uniform", "fc_corr", "free_adj", "inst_ones", "inst_alpha", "wave_alpha"]:
        summary[f"mse_{k}"] = float(np.mean([r[f"mse_{k}"] for r in rows]))
    for k in ["local_only", "uniform", "fc_corr", "free_adj", "inst_ones", "wave_alpha"]:
        summary[f"boot_vs_{k}"] = subject_boot(rows, f"delta_vs_{k}", seed + hash(k) % 1000, args.bootstrap)
        summary[f"beats_{k}"] = bool(summary[f"boot_vs_{k}"]["ci_lo"] > 0)

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (seed_dir / "per_epoch.json").write_text(json.dumps(rows, indent=2))
    return summary, rows


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_rows = []
    per = []
    for seed in seeds:
        s, rows = run_seed(args, seed, device, out_dir)
        per.append(s)
        all_rows.extend(rows)

    competitors = ["local_only", "uniform", "fc_corr", "free_adj", "inst_ones", "wave_alpha"]
    pooled = {
        "seeds": seeds,
        "n_rows": len(all_rows),
        "mse_inst_alpha": float(np.mean([r["mse_inst_alpha"] for r in all_rows])),
    }
    for k in ["local_only", "uniform", "fc_corr", "free_adj", "inst_ones", "wave_alpha", "inst_alpha"]:
        pooled[f"mse_{k}"] = float(np.mean([r[f"mse_{k}"] for r in all_rows]))
    gates = {}
    for k in competitors:
        b = subject_boot(all_rows, f"delta_vs_{k}", 700 + len(k), args.bootstrap)
        pooled[f"boot_vs_{k}"] = b
        gates[f"beats_{k}"] = bool(b["ci_lo"] > 0)
    pooled["gates"] = gates
    pooled["beats_all_external"] = all(
        gates[f"beats_{k}"] for k in ["local_only", "uniform", "fc_corr", "free_adj", "inst_ones"]
    )
    pooled["per_seed"] = {str(s["seed"]): {kk: s[kk] for kk in s if kk.startswith("beats_")} for s in per}

    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))
    md = [
        "# EEG baseline ablation (matched budget)",
        "",
        f"- seeds={seeds}, rows={len(all_rows)}",
        "",
        "| model | mse | vs ours (subject Δ, CI) | gate |",
        "|---|---:|---|---|",
    ]
    order = ["inst_alpha", "inst_ones", "free_adj", "fc_corr", "uniform", "local_only", "wave_alpha"]
    for k in order:
        if k == "inst_alpha":
            md.append(f"| **{k} (ours)** | {pooled[f'mse_{k}']:.4f} | — | — |")
        else:
            b = pooled[f"boot_vs_{k}"]
            md.append(
                f"| `{k}` | {pooled[f'mse_{k}']:.4f} | "
                f"{b['mean']:.4f} [{b['ci_lo']:.4f},{b['ci_hi']:.4f}] | "
                f"{'PASS' if gates[f'beats_{k}'] else 'FAIL'} |"
            )
    md += [
        "",
        f"- **beats_all_external** (local/uniform/fc/free/inst_ones): "
        f"**{'YES' if pooled['beats_all_external'] else 'NO'}**",
        "",
        "Reading: PASS means instantaneous+α has lower MSE than baseline with subject CI excluding 0.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[baseline] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
