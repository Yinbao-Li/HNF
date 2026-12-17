# -*- coding: utf-8 -*-
"""Physics-oriented evaluation of α (not just forecast MSE)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _edge_mask(station_mask: torch.Tensor, n: int) -> torch.Tensor:
    m = station_mask
    pair = m.unsqueeze(-1) & m.unsqueeze(-2)
    eye = torch.eye(n, device=m.device, dtype=torch.bool).unsqueeze(0)
    return pair & (~eye)


def alpha_edge_summary(
    alpha: torch.Tensor,
    dist_ij_km: torch.Tensor,
    station_mask: torch.Tensor,
) -> dict[str, float]:
    """Summarize α vs distance (mean over batch/time)."""
    a = alpha.detach()
    b, n, _, t = a.shape
    valid = _edge_mask(station_mask, n).unsqueeze(-1)
    a_m = a[valid.expand_as(a)]
    d_m = dist_ij_km.unsqueeze(-1).expand_as(a)[valid.expand_as(a)]
    if a_m.numel() == 0:
        return {
            "alpha_mean": float("nan"),
            "alpha_std": float("nan"),
            "alpha_dev_mean": float("nan"),
            "corr_alpha_dist": float("nan"),
        }
    a_np = a_m.cpu().numpy()
    d_np = d_m.cpu().numpy()
    if a_np.std() < 1e-8 or d_np.std() < 1e-8:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(a_np, d_np)[0, 1])
    return {
        "alpha_mean": float(a_np.mean()),
        "alpha_std": float(a_np.std()),
        "alpha_dev_mean": float(np.mean(np.abs(a_np - 1.0))),
        "corr_alpha_dist": corr,
    }


def forward_path_bias(
    alpha: torch.Tensor,
    dist_src_km: torch.Tensor,
    station_mask: torch.Tensor,
) -> dict[str, float]:
    """Prefer higher α on source→far edges than far→source (causal order).

    score = mean(α | d_src_i < d_src_j) - mean(α | d_src_i > d_src_j)
    >0 means energy is preferentially passed outward from nearer stations.
    """
    a = alpha.detach().mean(dim=-1)  # (B,N,N)
    b, n, _ = a.shape
    scores = []
    for bi in range(b):
        m = station_mask[bi]
        idx = torch.where(m)[0]
        if idx.numel() < 3:
            continue
        d = dist_src_km[bi, idx].nan_to_num(0.0)
        sub = a[bi][idx][:, idx]
        di = d.unsqueeze(1)
        dj = d.unsqueeze(0)
        fwd = sub[(di < dj)]
        bwd = sub[(di > dj)]
        if fwd.numel() == 0 or bwd.numel() == 0:
            continue
        scores.append(float((fwd.mean() - bwd.mean()).cpu()))
    if not scores:
        return {"forward_bias": float("nan"), "n_forward": 0}
    return {"forward_bias": float(np.mean(scores)), "n_forward": len(scores)}


def travel_time_residual_corr(
    alpha: torch.Tensor,
    dist_ij_km: torch.Tensor,
    p_rel_sec: torch.Tensor,
    station_mask: torch.Tensor,
    wave_speed_km_s: float = 6.0,
) -> dict[str, float]:
    """Correlate |α-1| with |Δp_ij - d_ij/c| (geometry travel-time residual)."""
    a = alpha.detach().mean(dim=-1)
    b, n, _ = a.shape
    vals_a = []
    vals_r = []
    c = max(float(wave_speed_km_s), 1e-3)
    for bi in range(b):
        m = station_mask[bi]
        idx = torch.where(m)[0]
        if idx.numel() < 3:
            continue
        p = p_rel_sec[bi, idx]
        if not torch.isfinite(p).all():
            continue
        sub_a = a[bi][idx][:, idx]
        sub_d = dist_ij_km[bi][idx][:, idx]
        dp = p.unsqueeze(1) - p.unsqueeze(0)
        resid = (dp - sub_d / c).abs()
        eye = torch.eye(idx.numel(), device=a.device, dtype=torch.bool)
        mask = ~eye
        vals_a.append((sub_a - 1.0).abs()[mask].cpu().numpy())
        vals_r.append(resid[mask].cpu().numpy())
    if not vals_a:
        return {"tt_resid_corr": float("nan")}
    aa = np.concatenate(vals_a)
    rr = np.concatenate(vals_r)
    if aa.std() < 1e-8 or rr.std() < 1e-8:
        return {"tt_resid_corr": float("nan")}
    return {"tt_resid_corr": float(np.corrcoef(aa, rr)[0, 1])}


def edge_alpha_tt_alignment(
    alpha: torch.Tensor,
    dist_ij_km: torch.Tensor,
    p_rel_sec: torch.Tensor,
    station_mask: torch.Tensor | None = None,
    wave_speed_km_s: float = 6.0,
    edge_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Picks-aware metric: edge-wise corr(|α-1|, |Δp - d/c|).

    Optional edge_mask (N,N bool): only those edges enter the correlation
    (used for train/eval holdout — avoids circular TT supervision claims).
    """
    if alpha.ndim == 2:
        a = alpha.detach()
        d = dist_ij_km
        p = p_rel_sec
        em = edge_mask
    elif alpha.ndim == 3:
        a = alpha.detach().mean(dim=-1)
        d = dist_ij_km
        p = p_rel_sec
        em = edge_mask
    else:
        a = alpha.detach()
        if a.ndim == 4:
            a = a.mean(dim=-1)
        out_corrs = []
        out_n = 0
        for bi in range(a.size(0)):
            m = station_mask[bi] if station_mask is not None else None
            ebi = edge_mask[bi] if edge_mask is not None else None
            sub = edge_alpha_tt_alignment(
                a[bi],
                dist_ij_km[bi],
                p_rel_sec[bi],
                station_mask=m,
                wave_speed_km_s=wave_speed_km_s,
                edge_mask=ebi,
            )
            if np.isfinite(sub["edge_tt_corr"]):
                out_corrs.append(sub["edge_tt_corr"])
                out_n += sub["edge_tt_n"]
        if not out_corrs:
            return {"edge_tt_corr": float("nan"), "edge_tt_n": 0}
        return {
            "edge_tt_corr": float(np.mean(out_corrs)),
            "edge_tt_n": int(out_n),
        }

    n = a.size(0)
    if station_mask is not None:
        if station_mask.ndim > 1:
            station_mask = station_mask.reshape(-1)
        idx = torch.where(station_mask.bool())[0]
        if idx.numel() < 3:
            return {"edge_tt_corr": float("nan"), "edge_tt_n": 0}
        a = a[idx][:, idx]
        d = d[idx][:, idx]
        p = p[idx]
        if em is not None:
            em = em[idx][:, idx]
        n = int(idx.numel())

    if not torch.isfinite(p).all():
        return {"edge_tt_corr": float("nan"), "edge_tt_n": 0}

    c = max(float(wave_speed_km_s), 1e-3)
    dp = p.unsqueeze(0) - p.unsqueeze(1)
    resid = (dp - d / c).abs()
    eye = torch.eye(n, device=a.device, dtype=torch.bool)
    mask = ~eye
    if em is not None:
        mask = mask & em.bool()
    if int(mask.sum().item()) < 3:
        return {"edge_tt_corr": float("nan"), "edge_tt_n": int(mask.sum().item())}
    dev = (a - 1.0).abs()[mask].detach().cpu().numpy()
    r = resid[mask].detach().cpu().numpy()
    if float(np.std(dev)) < 1e-8 or float(np.std(r)) < 1e-8:
        return {"edge_tt_corr": float("nan"), "edge_tt_n": int(dev.size)}
    return {
        "edge_tt_corr": float(np.corrcoef(dev, r)[0, 1]),
        "edge_tt_n": int(dev.size),
    }


def make_edge_holdout_masks(
    n: int,
    holdout_frac: float = 0.5,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split undirected edges into train/eval masks (symmetric, zero diagonal)."""
    device = device or torch.device("cpu")
    iu = torch.triu_indices(n, n, offset=1)
    n_edges = int(iu.size(1))
    n_eval = max(1, int(round(n_edges * holdout_frac)))
    n_eval = min(n_eval, n_edges - 1) if n_edges > 1 else 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_edges)
    eval_ids = perm[:n_eval]
    train_ids = perm[n_eval:]
    train_m = torch.zeros(n, n, dtype=torch.bool, device=device)
    eval_m = torch.zeros(n, n, dtype=torch.bool, device=device)
    for k in train_ids:
        i, j = int(iu[0, k]), int(iu[1, k])
        train_m[i, j] = train_m[j, i] = True
    for k in eval_ids:
        i, j = int(iu[0, k]), int(iu[1, k])
        eval_m[i, j] = eval_m[j, i] = True
    return train_m, eval_m


def path_consistency_score(
    alpha: torch.Tensor,
    dist_src_km: torch.Tensor,
    p_rel_sec: torch.Tensor,
    station_mask: torch.Tensor,
    wave_speed_km_s: float = 6.0,
) -> dict[str, float]:
    """Legacy proxy + skip when α has no variation (α≡1 baselines)."""
    a = alpha.detach()
    if float(a.std().cpu()) < 1e-6:
        return {"path_consistency": 0.0, "n_scores": 0}

    a_m = a.mean(dim=-1)
    b, n, _ = a_m.shape
    scores = []
    for bi in range(b):
        m = station_mask[bi]
        idx = torch.where(m)[0]
        if idx.numel() < 3:
            continue
        p = p_rel_sec[bi, idx]
        if not torch.isfinite(p).all():
            p = dist_src_km[bi, idx] / max(wave_speed_km_s, 1e-3)
        sub = a_m[bi][idx][:, idx]
        early = (-p).cpu().numpy()
        for j in range(idx.numel()):
            row = sub[:, j].cpu().numpy()
            if row.std() < 1e-8 or early.std() < 1e-8:
                continue
            scores.append(float(np.corrcoef(row, early)[0, 1]))
    if not scores:
        return {"path_consistency": float("nan"), "n_scores": 0}
    return {"path_consistency": float(np.nanmean(scores)), "n_scores": len(scores)}


@torch.no_grad()
def counterfactual_block_score(
    model,
    batch: dict[str, torch.Tensor],
    context_frac: float = 0.5,
    horizon: int = 20,
) -> dict[str, float]:
    """Block farthest half of edges; expect far-station rollout energy to drop."""
    if not hasattr(model, "counterfactual"):
        return {"cf_energy_drop_frac": float("nan")}
    x = batch["x"]
    mask = batch["station_mask"]
    b, n, t = x.shape
    ctx = max(2, int(t * context_frac))
    dist = batch["dist_ij_km"]
    block = torch.zeros(b, n, n, dtype=torch.bool, device=x.device)
    for bi in range(b):
        m = mask[bi]
        idx = torch.where(m)[0]
        if idx.numel() < 3:
            continue
        sub = dist[bi][idx][:, idx].clone()
        sub.fill_diagonal_(0)
        flat = sub.reshape(-1)
        k = max(1, flat.numel() // 2)
        thr = torch.topk(flat, k).values.min()
        blk = sub >= thr
        # map back
        full = torch.zeros(n, n, dtype=torch.bool, device=x.device)
        full[idx.unsqueeze(1), idx.unsqueeze(0)] = blk
        block[bi] = full

    try:
        cf = model.counterfactual(
            batch, edge_scale=1.0, context_len=ctx, horizon=horizon, block_mask=block
        )
    except Exception:
        return {"cf_energy_drop_frac": float("nan")}

    fact = cf["factual"]
    cff = cf["counterfactual"]
    if fact.numel() == 0:
        return {"cf_energy_drop_frac": float("nan")}

    # Far stations: top half by dist_src
    drops = []
    for bi in range(b):
        m = mask[bi]
        idx = torch.where(m)[0]
        if idx.numel() < 3:
            continue
        dsrc = batch["dist_src_km"][bi, idx].nan_to_num(0.0)
        med = dsrc.median()
        far = idx[dsrc >= med]
        e_f = fact[bi, far].pow(2).mean()
        e_c = cff[bi, far].pow(2).mean()
        drops.append(float((e_f - e_c).cpu()))
    if not drops:
        return {"cf_energy_drop_frac": float("nan"), "cf_energy_drop_mean": float("nan")}
    arr = np.asarray(drops)
    return {
        "cf_energy_drop_mean": float(arr.mean()),
        "cf_energy_drop_frac": float((arr > 0).mean()),
    }


def evaluate_batch(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    model=None,
) -> dict[str, Any]:
    from hnf.huygens_deviation.losses import masked_mse

    metrics: dict[str, Any] = {
        "pred_mse": float(
            masked_mse(out["pred_next"], out["target_next"], batch["station_mask"]).cpu()
        )
    }
    metrics.update(alpha_edge_summary(out["alpha"], batch["dist_ij_km"], batch["station_mask"]))
    metrics.update(
        path_consistency_score(
            out["alpha"], batch["dist_src_km"], batch["p_rel_sec"], batch["station_mask"]
        )
    )
    metrics.update(forward_path_bias(out["alpha"], batch["dist_src_km"], batch["station_mask"]))
    metrics.update(
        travel_time_residual_corr(
            out["alpha"], batch["dist_ij_km"], batch["p_rel_sec"], batch["station_mask"]
        )
    )
    metrics.update(
        edge_alpha_tt_alignment(
            out["alpha"],
            batch["dist_ij_km"],
            batch["p_rel_sec"],
            batch["station_mask"],
        )
    )
    if model is not None:
        metrics.update(counterfactual_block_score(model, batch))
    return metrics
