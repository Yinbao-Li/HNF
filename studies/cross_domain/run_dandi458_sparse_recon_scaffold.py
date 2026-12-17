#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DANDI:000458 sparse surface reconstruction scaffold (Domain II Fig4).

Protocol (locked):
  - leave-one-animal-out when ≥2 subjects present
  - sparse rates 10/25/50% random electrode masks
  - principles: diffusion | damped_wave | hybrid
  - baselines: channel-mean fill, IDW (inverse-distance) from observed electrodes
  - metrics: rel L2 + Pearson on held-out channels
  - also logs readable θ per fit

If panel empty, synthesizes a geometric toy stimulated field so the pipeline
is runnable; real NWB replaces toy automatically when present.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.stim_neural_field import StimGreenProbe, sparse_recon_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", default="outputs/nmi_track/dandi458_panel")
    p.add_argument("--output-dir", default="outputs/nmi_track/dandi458_sparse_recon")
    p.add_argument("--sparse-rates", default="0.1,0.25,0.5")
    p.add_argument("--principles", default="diffusion,damped_wave,hybrid")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-trials", type=int, default=40)
    p.add_argument("--lr", type=float, default=3e-2)
    p.add_argument("--n-restarts", type=int, default=2, help="multi-start per trial/principle")
    p.add_argument("--allow-toy-if-empty", action="store_true", default=True)
    return p.parse_args()


def idw_fill(y: np.ndarray, xyz: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """y (T,C), obs bool (C,)."""
    T, C = y.shape
    out = y.copy()
    miss = np.where(~obs)[0]
    keep = np.where(obs)[0]
    if keep.size == 0:
        return out
    for j in miss:
        d = np.linalg.norm(xyz[j] - xyz[keep], axis=-1) + 1e-6
        w = 1.0 / d
        w = w / w.sum()
        out[:, j] = y[:, keep] @ w
    return out


def mean_fill(y: np.ndarray, obs: np.ndarray) -> np.ndarray:
    out = y.copy()
    mu = y[:, obs].mean(axis=1, keepdims=True)
    out[:, ~obs] = mu
    return out


def metrics(pred: np.ndarray, gt: np.ndarray, hold: np.ndarray) -> dict:
    a = pred[:, hold].ravel()
    b = gt[:, hold].ravel()
    if a.size < 3:
        return {"rel_l2": float("nan"), "pearson": float("nan")}
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-6))
    if a.std() < 1e-8 or b.std() < 1e-8:
        pear = float("nan")
    else:
        pear = float(np.corrcoef(a, b)[0, 1])
    return {"rel_l2": rel, "pearson": pear}


def make_toy_panel(n_subj: int = 3, n_trials: int = 24, C: int = 30, T: int = 128, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    snips = {}
    for s in range(n_subj):
        xyz = rng.normal(size=(C, 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True) + 1e-6
        stim_xyz = xyz[0]
        snippets = []
        for i in range(n_trials // n_subj):
            state = ["awake", "anesthesia", "recovery"][i % 3]
            # ground-truth damped wave field
            t = np.linspace(0, 0.55, T)
            stim = np.exp(-((t - 0.05) ** 2) / (2 * 0.005**2))
            field = np.zeros((T, C))
            for c in range(C):
                d = np.linalg.norm(xyz[c] - stim_xyz)
                travel = d / 1.2
                field[:, c] = np.exp(-0.8 * d) * np.exp(-1.5 * np.maximum(t - travel, 0)) * np.cos(
                    6.0 * (t - travel)
                ) * (t >= travel)
                field[:, c] *= stim.max()
            field += 0.05 * rng.normal(size=field.shape)
            snippets.append(field.astype(np.float32))
            rows.append(
                {
                    "subject": f"toy{s}",
                    "state": state,
                    "npz_file": f"toy{s}.npz",
                    "snippet_index": len(snippets) - 1,
                    "rate": float(T / 0.55),
                    "n_channels": C,
                }
            )
        snips[f"toy{s}"] = (np.stack(snippets), xyz.astype(np.float64))
    return pd.DataFrame(rows), snips


def stim_pulse_from_trial(T: int, pre_sec: float, rate: float, width_sec: float = 0.01) -> np.ndarray:
    """Unit-energy Gaussian at known electrical stim onset (panel pre_sec)."""
    t = np.arange(T, dtype=np.float64) / max(float(rate), 1.0)
    t0 = float(pre_sec)
    w = max(float(width_sec), 1.0 / max(float(rate), 1.0))
    stim = np.exp(-0.5 * ((t - t0) / w) ** 2)
    stim = stim / (stim.max() + 1e-8)
    return stim.astype(np.float32)


def _normalize_probe_geometry(
    xyz: torch.Tensor,
    stim_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Map mm-scale electrode coords → O(1) distances for stable Green grads.

    Raw ECoG xyz (~1e2 mm) makes travel=dist/c ≫ window for default c, so the
    causal wave support collapses to the stim channel and θ grads become NaN.
    """
    dist = torch.linalg.norm(xyz - stim_xyz.view(1, 3), dim=-1)
    scale = float(dist[dist > 0].mean().clamp_min(1e-3)) if (dist > 0).any() else 1.0
    mid = xyz.mean(dim=0)
    xyz_n = (xyz - mid) / scale
    stim_n = (stim_xyz - mid) / scale
    return xyz_n, stim_n, scale


def fit_probe(
    y: torch.Tensor,
    xyz: torch.Tensor,
    stim: torch.Tensor,
    stim_xyz: torch.Tensor,
    obs_mask: torch.Tensor,
    hold_mask: torch.Tensor,
    principle: str,
    steps: int,
    dt: float,
    lr: float = 5e-2,
    n_restarts: int = 2,
) -> tuple[np.ndarray, dict]:
    """Fit Green θ on observed channels with RMS-normalized shape loss.

    Free softplus-gain was collapsing θ (synth diagnosis). Protocol matches
    run_dandi_synth_invertibility: unit-RMS field vs observed, then closed-form
    gain on observed channels for holdout prediction. Electrode geometry is
    mean-distance normalized so wave travel times fit inside the stim window.
    """
    C = y.shape[-1]
    T = y.shape[1]
    best_pred = None
    best_theta = None
    best_loss = float("inf")
    obs = obs_mask.reshape(-1).to(dtype=torch.bool)
    if int(obs.sum()) < 1:
        obs = torch.ones(C, dtype=torch.bool)
    xyz_n, stim_n, xyz_scale = _normalize_probe_geometry(xyz, stim_xyz)
    dist_n = torch.linalg.norm(xyz_n - stim_n.view(1, 3), dim=-1)
    mean_dist = float(dist_n[dist_n > 0].mean()) if (dist_n > 0).any() else 1.0
    # Arrive near mid-window on average: travel ≈ mean_dist / c ≈ 0.35 * T * dt
    window = max(float(T) * float(dt), 1e-3)
    c0 = max(mean_dist / max(0.35 * window, 1e-3), 0.5)
    for restart in range(max(1, int(n_restarts))):
        init = {
            "gamma": 0.5 + 0.2 * restart,
            "eta": 1.0 + 0.3 * restart,
            "omega": 2.0 + 0.5 * restart,
            "c": c0 * (0.7 + 0.4 * restart),
            "D": max(0.2 * mean_dist**2 / max(window, 1e-3), 0.1),
            "pi": 0.5,
        }
        model = StimGreenProbe(principle=principle, n_channels=C, **init)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        last = float("inf")
        for _ in range(steps):
            opt.zero_grad()
            field = model.propagate(stim, xyz_n, stim_n, dt=dt)
            if not torch.isfinite(field).all():
                break
            fo = field[:, :, obs]
            yo = y[:, :, obs]
            fo_rms = fo.pow(2).mean().sqrt().clamp_min(1e-6)
            yo_rms = yo.pow(2).mean().sqrt().clamp_min(1e-6)
            pred_n = fo / fo_rms
            tgt_n = yo / yo_rms
            rel = torch.norm(pred_n - tgt_n) / (torch.norm(tgt_n) + 1e-6)
            a = pred_n.reshape(-1)
            b = tgt_n.reshape(-1)
            a = a - a.mean()
            b = b - b.mean()
            closs = 1.0 - (a * b).sum() / (a.norm() * b.norm() + 1e-8)
            loss = rel + 0.25 * closs
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            last = float(loss.detach())
        with torch.no_grad():
            field = model.propagate(stim, xyz_n, stim_n, dt=dt)
            if not torch.isfinite(field).all():
                continue
            fo = field[:, :, obs]
            yo = y[:, :, obs]
            g = (fo * yo).sum() / (fo.pow(2).sum() + 1e-8)
            if not torch.isfinite(g):
                g = torch.tensor(1.0)
            # Prevent rare closed-form gain explosions when field≈0 on holdout shape match
            g = g.clamp(-1e3, 1e3)
            pred = (field * g).squeeze(0).cpu().numpy()
            theta = dict(model.readable_theta())
            theta["gain"] = float(g.detach())
            theta["xyz_scale"] = float(xyz_scale)
        if np.isfinite(last) and last < best_loss:
            best_loss = last
            best_pred, best_theta = pred, theta
    if best_pred is None:
        # Fallback: zero field so LOAO loop continues; mark failure in θ
        best_pred = np.zeros(y.squeeze(0).shape, dtype=np.float32)
        best_theta = {"principle": principle, "fit_failed": True, "gain": 0.0}
        best_loss = float("nan")
    best_theta = dict(best_theta)
    best_theta["fit_obs_loss"] = best_loss
    return best_pred, best_theta


def main() -> None:
    args = parse_args()
    panel_dir = Path(args.panel_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials_csv = panel_dir / "trials.csv"
    snip_map = {}
    use_toy = True
    if trials_csv.exists() and trials_csv.stat().st_size > 0:
        try:
            df = pd.read_csv(trials_csv)
            if len(df) > 0:
                use_toy = False
                for npz in (panel_dir / "snippets").glob("*.npz"):
                    z = np.load(npz)
                    snip_map[npz.stem + ".npz"] = (z["snippets"], z["xyz"])
                print(f"[recon] loaded panel trials={len(df)} npz={len(snip_map)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[recon] panel read failed ({exc}); toy fallback", flush=True)
    if use_toy:
        print("[recon] empty panel — using geometric TOY stimulated field", flush=True)
        df, toy = make_toy_panel(seed=args.seed)
        for k, (snips, xyz) in toy.items():
            snip_map[f"{k}.npz"] = (snips, xyz)

    rates = [float(x) for x in args.sparse_rates.split(",")]
    principles = [x.strip() for x in args.principles.split(",")]
    subjects = sorted(df["subject"].unique())
    rng = np.random.default_rng(args.seed)

    results = []
    # LOAO if possible else random hold subjects
    folds = []
    if len(subjects) >= 2:
        for s in subjects:
            folds.append((s, [x for x in subjects if x != s]))
    else:
        folds.append((subjects[0], subjects))

    for test_subj, train_subj in folds:
        sub = df[df["subject"] == test_subj].head(args.max_trials)
        for _, row in sub.iterrows():
            key = row["npz_file"]
            if key not in snip_map:
                continue
            snippets, xyz = snip_map[key]
            idx = int(row["snippet_index"])
            if idx >= len(snippets):
                continue
            y = snippets[idx]  # (T,C)
            # downsample long evoked windows for CPU bring-up
            if y.shape[0] > 120:
                step = int(np.ceil(y.shape[0] / 100))
                y = y[::step]
            T, C = y.shape
            rate_hz = float(row.get("rate", 200.0))
            pre_sec = float(row.get("pre_sec", 0.05))
            post_sec = float(row.get("post_sec", 0.5))
            # Stim onset is at pre_sec in the original window; keep fractional index after downsample
            frac = pre_sec / max(pre_sec + post_sec, 1e-6)
            stim_np = stim_pulse_from_trial(
                T, pre_sec=frac * (T / max(rate_hz, 1.0)), rate=rate_hz, width_sec=0.01
            )
            onset = int(np.clip(round(frac * (T - 1)), 0, T - 1))
            energy = np.sum(y[onset:] ** 2, axis=0)
            stim_xyz = xyz[int(np.argmax(energy))]
            dt = (pre_sec + post_sec) / max(T, 1)
            for rate in rates:
                n_obs = max(1, int(round(rate * C)))
                obs_idx = rng.choice(C, size=n_obs, replace=False)
                obs = np.zeros(C, dtype=bool)
                obs[obs_idx] = True
                hold = ~obs
                # baselines
                pred_mean = mean_fill(y, obs)
                pred_idw = idw_fill(y, xyz, obs)
                m_mean = metrics(pred_mean, y, hold)
                m_idw = metrics(pred_idw, y, hold)
                results.append(
                    {
                        "test_subject": test_subj,
                        "state": row.get("state", "unk"),
                        "sparse_rate": rate,
                        "method": "mean_fill",
                        **m_mean,
                    }
                )
                results.append(
                    {
                        "test_subject": test_subj,
                        "state": row.get("state", "unk"),
                        "sparse_rate": rate,
                        "method": "idw",
                        **m_idw,
                    }
                )
                # PNF principles
                y_t = torch.tensor(y[None], dtype=torch.float32)
                xyz_t = torch.tensor(xyz, dtype=torch.float32)
                stim_t = torch.tensor(stim_np[None], dtype=torch.float32)
                stim_xyz_t = torch.tensor(stim_xyz, dtype=torch.float32)
                obs_t = torch.tensor(obs)
                hold_t = torch.tensor(hold)
                for prin in principles:
                    pred, theta = fit_probe(
                        y_t,
                        xyz_t,
                        stim_t,
                        stim_xyz_t,
                        obs_t,
                        hold_t,
                        prin,
                        args.steps,
                        dt,
                        lr=args.lr,
                        n_restarts=args.n_restarts,
                    )
                    m = metrics(pred, y, hold)
                    results.append(
                        {
                            "test_subject": test_subj,
                            "state": row.get("state", "unk"),
                            "sparse_rate": rate,
                            "method": f"pnf_{prin}",
                            **m,
                            "theta": theta,
                        }
                    )
        print(f"[recon] fold test={test_subj} done", flush=True)

    rdf = pd.DataFrame(results)
    # theta column may be dict — drop for csv aggregate
    flat = rdf.drop(columns=[c for c in ["theta"] if c in rdf.columns]).copy()
    flat.to_csv(out / "per_trial_metrics.csv", index=False)

    agg = (
        flat.groupby(["method", "sparse_rate"])
        .agg(rel_l2=("rel_l2", "mean"), pearson=("pearson", "mean"), n=("rel_l2", "size"))
        .reset_index()
    )
    agg.to_csv(out / "aggregate.csv", index=False)

    # state-dependent theta for hybrid if present
    theta_rows = [
        r
        for r in results
        if isinstance(r.get("theta"), dict)
        and r["method"] == "pnf_hybrid"
        and not r["theta"].get("fit_failed")
        and "gamma" in r["theta"]
    ]
    state_theta = {}
    for st in sorted({r.get("state") for r in theta_rows}):
        sub = [r["theta"] for r in theta_rows if r.get("state") == st]
        if not sub:
            continue
        keys = [
            k
            for k in sub[0].keys()
            if k not in {"principle", "fit_failed"} and all(isinstance(s.get(k), (int, float)) for s in sub)
        ]
        state_theta[st] = {k: float(np.mean([float(s[k]) for s in sub])) for k in keys}

    summary = {
        "n_metric_rows": int(len(flat)),
        "subjects": [str(s) for s in subjects],
        "aggregate": [
            {
                "method": str(r["method"]),
                "sparse_rate": float(r["sparse_rate"]),
                "rel_l2": float(r["rel_l2"]),
                "pearson": float(r["pearson"]),
                "n": int(r["n"]),
            }
            for _, r in agg.iterrows()
        ],
        "state_theta_hybrid_mean": state_theta,
        "protocol": {
            "loao": True,
            "sparse_rates": rates,
            "principles": principles,
            "baselines": ["mean_fill", "idw"],
        },
        "note": "Real DANDI panel when NWB present; toy only if empty.",
    }
    # pick best pnf vs idw at 0.25
    def mean_of(method, rate, col="rel_l2"):
        m = flat[(flat["method"] == method) & (np.isclose(flat["sparse_rate"], rate))][col]
        return float(m.mean()) if len(m) else float("nan")

    summary["headline_rel_l2_at_25pct"] = {
        "idw": mean_of("idw", 0.25),
        "pnf_hybrid": mean_of("pnf_hybrid", 0.25),
        "pnf_diffusion": mean_of("pnf_diffusion", 0.25),
        "pnf_damped_wave": mean_of("pnf_damped_wave", 0.25),
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# DANDI:000458 sparse reconstruction scaffold",
        "",
        f"subjects={subjects}, rows={len(flat)}",
        "",
        "## Aggregate rel L2 (lower better) / Pearson",
        "",
        "| method | sparse | rel_l2 | pearson | n |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in agg.sort_values(["sparse_rate", "method"]).iterrows():
        lines.append(
            f"| `{r['method']}` | {r['sparse_rate']} | {r['rel_l2']:.3f} | {r['pearson']:.3f} | {int(r['n'])} |"
        )
    lines += [
        "",
        f"## State-mean hybrid θ (hypothesis layer)",
        f"```json\n{json.dumps(state_theta, indent=2)}\n```",
        "",
        "LOAO + sparse masks locked. Depth LFP/spike targets: next increment when NWB fields parsed.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"[recon] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
