# -*- coding: utf-8 -*-
"""CF geometry gates on EEG baselines vs instantaneous+α (mechanism vs MSE).

For each epoch, fit several predictors, then evaluate counterfactuals **without refit**:
  - wrong geometry (scramble dist; for FC/free use scrambled FC or permuted adj)
  - permute coupling edges

Reports subject-bootstrap Δ for CF gaps, and a Pareto table (MSE vs CF-geom gain).

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_baseline_cf_pareto.py \\
    --max-epochs 128 --seeds 42,43,44 --device cuda \\
    --output-dir outputs/propagation_dynamics/eeg_baseline_cf_pareto_v1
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
from hnf.huygens_deviation.event_invert import scramble_geometry_null
from hnf.huygens_deviation.local_response import LocalResponse
from hnf.huygens_deviation.losses import masked_mse
from hnf.huygens_deviation.rollout import RolloutPredictor
from hnf.propagation_dynamics.priors import _mask_amp
from hnf.propagation_dynamics.regime_invert import (
    RegimeDistanceInverter,
    RegimeInvertConfig,
    fit_shared_response,
)
from studies.eeg.run_eeg_baseline_ablation import (
    FixedMatrixPrior,
    _pred_loss,
    corr_amp_from_x,
    ones_alpha,
    subject_boot,
    uniform_amp,
)
from studies.eeg.run_eeg_instantaneous_harden import permute_alpha_edges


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
        default="outputs/propagation_dynamics/eeg_baseline_cf_pareto_v1",
    )
    return p.parse_args()


def make_cfg(args: argparse.Namespace) -> RegimeInvertConfig:
    return RegimeInvertConfig(
        steps=args.steps,
        lr=5e-2,
        alpha_prior=1e-2,
        freeze_self=True,
        freeze_response=True,
        horizon=args.horizon,
        gamma=2.0,
        wave_speed=2.0,
    )


class FittedCoupling(nn.Module):
    """Holds prior amp (+ optional α) and response for CF eval."""

    def __init__(self, prior, response, alpha_2d: torch.Tensor | None = None):
        super().__init__()
        self.prior = prior
        self.response = response
        self.rollout = RolloutPredictor(prior, response)
        self.register_buffer(
            "alpha0",
            alpha_2d.detach() if alpha_2d is not None else torch.tensor(0.0),
        )
        self._has_alpha = alpha_2d is not None

    def amp_lag(self, dist, dt, mask, p):
        return self.prior(dist, dt, mask, p_rel_sec=p, lag_mode="geometry")

    @torch.no_grad()
    def eval_mse(self, x, dist, dt, p, amp_override=None, alpha_override=None, horizon=5):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        n = x.size(1)
        dist_b = dist.unsqueeze(0) if dist.ndim == 2 else dist
        dt_b = dt.view(1) if dt.ndim == 0 else dt
        mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        p_b = p.unsqueeze(0) if p.ndim == 1 else p
        if amp_override is not None:
            prior = FixedMatrixPrior(amp_override)
            roll = RolloutPredictor(prior, self.response)
        else:
            roll = self.rollout
        if alpha_override is not None:
            a2d = alpha_override
        elif self._has_alpha:
            a2d = self.alpha0
        else:
            a2d = ones_alpha(n, x.device)
        alpha = a2d.unsqueeze(0).unsqueeze(-1).expand(1, n, n, x.size(-1))
        return float(_pred_loss(roll, x, alpha, dist_b, dt_b, mask, p_b, horizon).cpu())


def fit_local(x, dist, dt, p, steps, lr, horizon, device) -> FittedCoupling:
    n = x.size(0)
    xx = x.unsqueeze(0)
    prior = FixedMatrixPrior(torch.zeros(n, n, device=device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_nb.fill_(0.0)
        resp.w_self.fill_(0.5)
    resp.w_nb.requires_grad_(False)
    roll = RolloutPredictor(prior, resp)
    opt = torch.optim.Adam([resp.w_self, resp.bias], lr=lr)
    dist_b, dt_b = dist.unsqueeze(0), dt.view(1)
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).backward()
        opt.step()
    return FittedCoupling(prior, resp, None)


def fit_fixed_amp_model(x, dist, dt, p, amp, steps, lr, horizon, device) -> FittedCoupling:
    n = x.size(0)
    xx = x.unsqueeze(0)
    prior = FixedMatrixPrior(amp.to(device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_self.fill_(0.0)
        resp.w_nb.fill_(1.0)
    resp.w_self.requires_grad_(False)
    roll = RolloutPredictor(prior, resp)
    opt = torch.optim.Adam([q for q in resp.parameters() if q.requires_grad], lr=lr)
    dist_b, dt_b = dist.unsqueeze(0), dt.view(1)
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).backward()
        opt.step()
    with torch.no_grad():
        resp.w_nb.clamp_(0.05, 3.0)
    return FittedCoupling(prior, resp, None)


def fit_free_adj_model(x, dist, dt, p, steps, lr, horizon, device) -> tuple[FittedCoupling, torch.Tensor]:
    n = x.size(0)
    xx = x.unsqueeze(0)
    logit = nn.Parameter(torch.zeros(n, n, device=device))
    resp = LocalResponse("affine").to(device)
    with torch.no_grad():
        resp.w_self.fill_(0.0)
        resp.w_nb.fill_(1.0)
    resp.w_self.requires_grad_(False)

    class _P(nn.Module):
        def forward(self, dist_ij_km, dt_sec, station_mask=None, p_rel_sec=None, lag_mode="geometry"):
            del dt_sec, p_rel_sec, lag_mode
            a = F.softplus(logit) * (1.0 - torch.eye(n, device=logit.device))
            a = a / a.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            if dist_ij_km.ndim == 3:
                a = a.unsqueeze(0).expand(dist_ij_km.size(0), -1, -1)
            return a, torch.zeros_like(dist_ij_km, dtype=torch.long)

    prior = _P()
    roll = RolloutPredictor(prior, resp)
    opt = torch.optim.Adam([logit, resp.w_nb, resp.bias], lr=lr)
    dist_b, dt_b = dist.unsqueeze(0), dt.view(1)
    mask = torch.ones(1, n, dtype=torch.bool, device=device)
    p_b = p.unsqueeze(0)
    alpha = ones_alpha(n, device).unsqueeze(0).unsqueeze(-1).expand(1, n, n, xx.size(-1))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _pred_loss(roll, xx, alpha, dist_b, dt_b, mask, p_b, horizon).backward()
        opt.step()
    with torch.no_grad():
        resp.w_nb.clamp_(0.05, 3.0)
        amp = F.softplus(logit) * (1.0 - torch.eye(n, device=device))
        amp = amp / amp.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    # freeze amp into FixedMatrixPrior for CF overrides
    return FittedCoupling(FixedMatrixPrior(amp.detach()), resp, None), amp.detach()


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
    cfg = make_cfg(args)
    pool = [ds[i] for i in range(min(args.shared_pool, len(ds)))]
    shared = fit_shared_response(pool, "instantaneous", cfg, device, steps=args.shared_steps)
    rows = []
    for i in range(len(ds)):
        sample = ds[i]
        x = sample["x"].to(device)
        dist = sample["dist_ij_km"].to(device)
        p = sample["p_rel_sec"].to(device)
        dt = sample["dt_sec"].to(device)
        n = int(sample["n_stations"])
        sid = sample["source_id"]

        # ours
        inv = RegimeDistanceInverter("instantaneous", cfg).to(device)
        inv.load_response({k: v.to(device) for k, v in shared["state_dict"].items()})
        fit = inv.invert_event(x, dist, dt, p)
        alpha = fit["alpha"]
        mse_ours = float(fit["pred_mse"])
        gen_g = torch.Generator(device=device)
        gen_g.manual_seed(seed + 31 * i + 5)
        dist_g = scramble_geometry_null(dist, gen=gen_g)
        mse_ours_cf_g = inv.eval_with_alpha(x, dist_g, dt, p, alpha)
        gen_a = torch.Generator(device=device)
        gen_a.manual_seed(seed + 53 * i + 7)
        mse_ours_cf_a = inv.eval_with_alpha(x, dist, dt, p, permute_alpha_edges(alpha, gen_a))

        # local
        local = fit_local(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
        mse_local = local.eval_mse(x, dist, dt, p, horizon=args.horizon)
        # CF geom meaningless for amp=0 → expect ~0 gap; still record
        mse_local_cf_g = local.eval_mse(x, dist_g, dt, p, horizon=args.horizon)

        # fc
        amp_fc = corr_amp_from_x(x)
        fc = fit_fixed_amp_model(x, dist, dt, p, amp_fc, args.steps, 5e-2, args.horizon, device)
        mse_fc = fc.eval_mse(x, dist, dt, p, horizon=args.horizon)
        # wrong geom: recompute FC? keep amp, change dist unused — CF on permute amp
        mse_fc_cf_a = fc.eval_mse(
            x, dist, dt, p, amp_override=permute_alpha_edges(amp_fc, gen_a), horizon=args.horizon
        )
        # scramble channels then FC (wave-null style geometry/signal break via amp from shuffled x)
        x_shuf = x[torch.randperm(n, generator=gen_g, device=device)]
        amp_fc_g = corr_amp_from_x(x_shuf)
        mse_fc_cf_g = fc.eval_mse(x, dist, dt, p, amp_override=amp_fc_g, horizon=args.horizon)

        # free adj
        free, amp_free = fit_free_adj_model(x, dist, dt, p, args.steps, 5e-2, args.horizon, device)
        mse_free = free.eval_mse(x, dist, dt, p, horizon=args.horizon)
        mse_free_cf_a = free.eval_mse(
            x, dist, dt, p, amp_override=permute_alpha_edges(amp_free, gen_a), horizon=args.horizon
        )
        perm = torch.randperm(n, generator=gen_g, device=device)
        amp_free_g = amp_free[perm][:, perm]
        mse_free_cf_g = free.eval_mse(x, dist, dt, p, amp_override=amp_free_g, horizon=args.horizon)

        eps = 1e-6
        row = {
            "seed": seed,
            "source_id": sid,
            "subject_id": sample["subject_id"],
            "mse_ours": mse_ours,
            "mse_local": mse_local,
            "mse_fc": mse_fc,
            "mse_free": mse_free,
            "cf_geom_ours": mse_ours_cf_g - mse_ours,
            "cf_aperm_ours": mse_ours_cf_a - mse_ours,
            "cf_geom_local": mse_local_cf_g - mse_local,
            "cf_geom_fc": mse_fc_cf_g - mse_fc,
            "cf_aperm_fc": mse_fc_cf_a - mse_fc,
            "cf_geom_free": mse_free_cf_g - mse_free,
            "cf_aperm_free": mse_free_cf_a - mse_free,
            "rel_cf_geom_ours": (mse_ours_cf_g - mse_ours) / max(mse_ours, eps),
            "rel_cf_geom_local": (mse_local_cf_g - mse_local) / max(mse_local, eps),
            "rel_cf_geom_fc": (mse_fc_cf_g - mse_fc) / max(mse_fc, eps),
            "rel_cf_geom_free": (mse_free_cf_g - mse_free) / max(mse_free, eps),
        }
        rows.append(row)
        print(
            f"[cf-pareto] s{seed} {len(rows)}/{len(ds)} {sid} "
            f"ours={mse_ours:.3f} Δg={row['cf_geom_ours']:.3f} | "
            f"free={mse_free:.3f} Δg={row['cf_geom_free']:.3f} | "
            f"local={mse_local:.3f} Δg={row['cf_geom_local']:.3f}",
            flush=True,
        )

    summary = {"seed": seed, "n": len(rows)}
    for name in ["ours", "local", "fc", "free"]:
        summary[f"mse_{name}"] = float(np.mean([r[f"mse_{name}"] for r in rows]))
        summary[f"boot_cf_geom_{name}"] = subject_boot(
            rows, f"cf_geom_{name}", seed + 11 + len(name), args.bootstrap
        )
        summary[f"cf_geom_pass_{name}"] = bool(summary[f"boot_cf_geom_{name}"]["ci_lo"] > 0)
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
    for seed in seeds:
        _, rows = run_seed(args, seed, device, out_dir)
        all_rows.extend(rows)

    models = ["ours", "fc", "free", "local"]
    pooled = {"seeds": seeds, "n_rows": len(all_rows), "models": {}}
    for m in models:
        block = {
            "mse": float(np.mean([r[f"mse_{m}"] for r in all_rows])),
            "boot_cf_geom": subject_boot(all_rows, f"cf_geom_{m}", 800 + len(m), args.bootstrap),
            "boot_rel_cf_geom": subject_boot(all_rows, f"rel_cf_geom_{m}", 900 + len(m), args.bootstrap),
        }
        if m in {"ours", "fc", "free"}:
            key = f"cf_aperm_{m}" if m != "ours" else "cf_aperm_ours"
            # ours uses cf_aperm_ours; fc/free use cf_aperm_*
            k = "cf_aperm_ours" if m == "ours" else f"cf_aperm_{m}"
            block["boot_cf_aperm"] = subject_boot(all_rows, k, 850 + len(m), args.bootstrap)
        block["cf_geom_pass"] = bool(block["boot_cf_geom"]["ci_lo"] > 0)
        pooled["models"][m] = block

    pooled["mechanism_advantage"] = bool(
        pooled["models"]["ours"]["cf_geom_pass"]
        and not pooled["models"]["local"]["cf_geom_pass"]
        and pooled["models"]["ours"]["boot_rel_cf_geom"]["mean"]
        > pooled["models"]["free"]["boot_rel_cf_geom"]["mean"]
    )
    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled, indent=2))

    md = [
        "# Baseline CF Pareto (mechanism vs MSE)",
        "",
        f"- seeds={seeds}, rows={len(all_rows)}",
        "",
        "| model | mse ↓ | CF-geom Δ (subject) | CF-geom pass | rel CF-geom |",
        "|---|---:|---|---|---:|",
    ]
    for m in models:
        b = pooled["models"][m]
        md.append(
            f"| `{m}` | {b['mse']:.4f} | "
            f"{b['boot_cf_geom']['mean']:.4f} "
            f"[{b['boot_cf_geom']['ci_lo']:.4f},{b['boot_cf_geom']['ci_hi']:.4f}] | "
            f"{'PASS' if b['cf_geom_pass'] else 'FAIL'} | "
            f"{b['boot_rel_cf_geom']['mean']:.3f} |"
        )
    md += [
        "",
        f"- **mechanism_advantage** (ours CF-geom PASS, local FAIL, ours rel > free rel): "
        f"**{'YES' if pooled['mechanism_advantage'] else 'NO'}**",
        "",
        "Interpretation: lower MSE alone is not success; geometry-bound CF gap is the mechanism score.",
        "",
    ]
    (out_dir / "AGGREGATE.md").write_text("\n".join(md))
    print((out_dir / "AGGREGATE.md").read_text())
    print(f"[cf-pareto] done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
