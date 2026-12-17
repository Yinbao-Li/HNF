#!/usr/bin/env python3
"""Few-shot adaptation of STEAD-trained pickers to InSight marsquakes, event-level K-fold CV.

Evaluation windows are exactly those of studies/medium_probes/eval_mars.py (same seed / k / band); each fold's
held-out events are scored by a model fine-tuned only on the other folds' events. Training windows
are fresh random crops (pick anywhere in [crop_min, crop_max] model s) plus extra pre-event noise.
Schedule is fixed a priori (no in-fold model selection). `--train-frac` subsamples training events
to trace a label-scarcity curve.

Variants
  c2f:full  all weights            c2f:phys  only Huygens kernel params + logit scales (≈50 scalars)
  c2f:plain all weights, STEAD recipe without the noise-trace penalties (softplus / noise-max)
  modes combine with '+': gfNN sets the propose_refine gate floor to NN/100, unc widens each label to
  the MQS pick uncertainty (half-width; fixed --label-sigma when missing), e.g. c2f:scratch+plain+gf25:ckpt
  *:scratch same architecture as the checkpoint, random init, Mars data only
  sbc:full  EQT / PhaseNet (same STEAD augmentation recipe), all weights

  python studies/medium_probes/mars_fewshot.py --time-scale 3 --wave-dir data/mars/wave_long --output outputs/mars/fs_k3.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from obspy import UTCDateTime, read

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from studies.medium_probes.eval_mars import (LF_FAMILY, P_PH, S_PH, T, band_for, build_windows, cut,  # noqa: E402
                             event_table, infer, score, summarize)
from common.eval_shift_invariance import load_sbc  # noqa: E402
from common.sweep_stead_c2f_threshold import load_model  # noqa: E402
from common.train_sb_stead_aug import loss_fn as sb_loss  # noqa: E402

PHYS_KEYS = (".kernel.", "logit_scale", "wave_bias", "env_scale")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--picks", type=Path, default=Path("data/mars/mqs_v14_picks.csv"))
    p.add_argument("--wave-dir", type=Path, default=Path("data/mars/wave_long"))
    p.add_argument("--variants", default="imp_full=c2f:full:outputs/stead_c2f_imp_RSP/last.pt,"
                                         "imp_phys=c2f:phys:outputs/stead_c2f_imp_RSP/last.pt,"
                                         "eqt_aug=sbc:full:outputs/sb_aug_eqt/last.pt,"
                                         "pn_aug=sbc:full:outputs/sb_aug_phasenet/last.pt")
    p.add_argument("--qualities", default="A,B,C")
    p.add_argument("--band", default="0.1,9")
    p.add_argument("--family-band", action="store_true", default=True)
    p.add_argument("--time-scale", type=float, default=3.0)
    p.add_argument("--pick-min", type=float, default=10.0)
    p.add_argument("--pick-max", type=float, default=45.0)
    p.add_argument("--noise-gap", type=float, default=30.0)
    p.add_argument("--crop-min", type=float, default=5.0, help="training crops: pick position, model s")
    p.add_argument("--crop-max", type=float, default=55.0)
    p.add_argument("--crops-per-pick", type=int, default=8)
    p.add_argument("--noise-per-event", type=int, default=4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-full", type=float, default=1e-4)
    p.add_argument("--lr-phys", type=float, default=1e-2)
    p.add_argument("--lr-scratch-c2f", type=float, default=5e-4)
    p.add_argument("--lr-scratch-sb", type=float, default=1e-3)
    p.add_argument("--label-sigma", type=float, default=1.0, help="model s")
    p.add_argument("--refine-sigma", type=float, default=0.5, help="model s (c2f refine supervision)")
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--tolerances", default="1,2,5,10")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-sol", type=int, default=0,
                   help=">0: keep only events before this sol (design split; later events are held out)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("outputs/mars/fs_k3.json"))
    return p.parse_args()


def train_pool(args, picks, events, rng):
    """Random training crops per event: (waves (N,3,T), labels DataFrame with p/s idx, masks, det)."""
    k, span = args.time_scale, 60.0 * args.time_scale
    qual = set(args.qualities.split(","))
    busy = [(r.event, r.start - 60, r.end + 60) for r in events.itertuples()
            if r.start is not None and r.end is not None]
    onset = picks[picks.phase.isin(P_PH | S_PH) & picks.quality.isin(qual) & (picks.preferred == 1)]
    win, lab = [], []
    for ev, x in onset.groupby("event"):
        path = args.wave_dir / f"{ev}.mseed"
        if not path.exists():
            continue
        st = read(str(path))
        band = band_for(args, x.type.iloc[0], k)
        def first(phs):
            y = x[x.phase.isin(phs)]
            if not len(y):
                return None, np.nan
            r = y.iloc[int(np.argmin([UTCDateTime(t).timestamp for t in y.time]))]
            u = np.nanmax([r.unc_lo, r.unc_hi]) if np.isfinite([r.unc_lo, r.unc_hi]).any() else np.nan
            return UTCDateTime(r.time), float(u)

        (tp, up), (ts, us) = first(P_PH), first(S_PH)
        for t_pick in [t for t in (tp, ts) if t is not None]:
            for _ in range(args.crops_per_pick):
                t0 = t_pick - rng.uniform(args.crop_min, args.crop_max) * k
                w = cut(st, t0, span, band)
                if w is None:
                    continue
                idx = lambda t: -1.0 if t is None or not (0 <= t - t0 < span) else (t - t0) / span * T  # noqa: E731
                win.append(w)
                lab.append({"event": ev, "p_idx": idx(tp), "s_idx": idx(ts), "p_mask": float(tp is not None),
                            "s_mask": float(ts is not None), "det": 1.0, "p_unc": up / k, "s_unc": us / k})
        ev_row = events[events.event == ev].iloc[0]
        anchor = min([t for t in (tp, ts, ev_row.start) if t is not None])
        for j in range(args.noise_per_event):
            t1 = anchor - args.noise_gap - j * 0.5 * span - rng.uniform(0, 0.25 * span)
            t0 = t1 - span
            if any(e != ev and not (t1 < a or t0 > b) for e, a, b in busy):
                continue
            w = cut(st, t0, span, band)
            if w is not None:
                win.append(w)
                lab.append({"event": ev, "p_idx": -1.0, "s_idx": -1.0, "p_mask": 1.0, "s_mask": 1.0, "det": 0.0,
                            "p_unc": np.nan, "s_unc": np.nan})
    return np.stack(win), pd.DataFrame(lab)


def gauss(idx: torch.Tensor, sigma) -> torch.Tensor:
    t = torch.arange(T, device=idx.device, dtype=torch.float32).unsqueeze(0)
    sigma = sigma.unsqueeze(-1) if torch.is_tensor(sigma) else sigma
    g = torch.exp(-0.5 * ((t - idx.unsqueeze(-1)) / sigma) ** 2)
    return g * (idx >= 0).float().unsqueeze(-1)


def make_batch(waves, lab, sel, rng, device, args, unc_labels=False):
    x = torch.from_numpy(waves[sel]).to(device)
    x = x * torch.from_numpy(rng.choice([-1.0, 1.0], size=(len(sel), 1, 1)).astype(np.float32)).to(device)
    x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    r = lab.iloc[sel]
    col = lambda c: torch.tensor(r[c].to_numpy(), dtype=torch.float32, device=device)  # noqa: E731
    p_idx, s_idx = col("p_idx"), col("s_idx")
    bins = T / 60.0
    if unc_labels:
        # MQS uncertainty is a half-width in Mars s (converted to model s); missing → fixed sigma
        sig = lambda c: torch.clamp(torch.nan_to_num(col(c) / 2, nan=args.label_sigma), min=args.label_sigma) * bins  # noqa: E731
        p_sig, s_sig = sig("p_unc"), sig("s_unc")
    else:
        p_sig = s_sig = args.label_sigma * bins
    return {"x": x.transpose(1, 2).contiguous(), "p_idx": p_idx, "s_idx": s_idx,
            "p2_idx": torch.full_like(p_idx, -1), "s2_idx": torch.full_like(s_idx, -1),
            "p_valid": (p_idx >= 0).float(), "s_valid": (s_idx >= 0).float(),
            "p_target": gauss(p_idx, p_sig), "s_target": gauss(s_idx, s_sig),
            "p_ref": gauss(p_idx, args.refine_sigma * bins), "s_ref": gauss(s_idx, args.refine_sigma * bins),
            "p_mask": col("p_mask"), "s_mask": col("s_mask"), "det": col("det")}


def c2f_loss(model, b, noise_terms=True):
    """STEAD imp recipe weights: det 1, pick 2, noise 0.15, wave-sup 0.5, refine 1, noise-max 0.1."""
    t = torch.linspace(0.0, 60.0, T, device=b["x"].device).view(1, T, 1).expand(b["x"].size(0), -1, -1)
    out = model(b["x"], t)
    bce = lambda a, y, m: (F.binary_cross_entropy_with_logits(a.float(), y, reduction="none") * m).mean()  # noqa: E731
    pm, sm = b["p_mask"].unsqueeze(-1), b["s_mask"].unsqueeze(-1)
    noise = (b["det"] < 0.5).float()
    loss = (F.binary_cross_entropy_with_logits(out["det"].float(), b["det"])
            + 2.0 * (bce(out["p"], b["p_target"], pm) + bce(out["s"], b["s_target"], sm))
            + 0.5 * (bce(out["p_wave"], b["p_target"], pm) + bce(out["s_wave"], b["s_target"], sm))
            + 1.0 * (bce(out["p_ref"], b["p_ref"], pm) + bce(out["s_ref"], b["s_ref"], sm)))
    if not noise_terms:
        return loss
    loss = loss + 0.15 * ((F.softplus(out["p"].float()) + F.softplus(out["s"].float())) * noise.unsqueeze(-1)).mean()
    mx = F.softplus(out["p"].float().amax(-1)) + F.softplus(out["s"].float().amax(-1))
    return loss + 0.1 * (mx * noise).sum() / noise.sum().clamp_min(1.0)


def parse_mode(mode: str) -> tuple[str, set[str], float]:
    """'scratch+plain+gf25+unc' → base mode, flags, gate floor. plain = no noise-trace penalties,
    gfNN = propose_refine gate floor NN/100, unc = MQS-uncertainty label widths."""
    toks = mode.split("+")
    base = next((t for t in toks if t in {"full", "phys", "scratch"}), "full")
    gf = next((int(t[2:]) / 100 for t in toks if t.startswith("gf")), None)
    return base, set(toks), gf


def load_variant(spec, device):
    kind, mode_s, path = spec.split(":", 2)
    mode, flags, gf = parse_mode(mode_s)
    if kind == "c2f":
        model = load_model(Path(path), device)[0]
        tag = "c2f"
        if mode == "scratch":
            from hnf.picking_coarse_to_fine import build_c2f_picker
            cfg = torch.load(path, map_location="cpu", weights_only=False).get("args", {})
            keys = model.state_dict().keys()
            model = _rebuild_c2f(cfg, build_c2f_picker).to(device)
            assert model.state_dict().keys() == keys
    else:
        name, model = load_sbc(Path(path), device)
        tag = "sbc:" + name
        if mode == "scratch":
            from common.train_sb_stead_aug import build
            model = build(name).to(device)
    if gf is not None:
        model.gate_floor = gf
    for n, prm in model.named_parameters():
        prm.requires_grad_(mode != "phys" or any(s in n for s in PHYS_KEYS))
    return tag, mode, flags, model


def _rebuild_c2f(cfg, build):
    """Same architecture as tools.sweep_stead_c2f_threshold.load_model, randomly initialised."""
    return build(
        fine_len=int(cfg.get("fine_len", 6000)), coarse_len=int(cfg.get("coarse_len", 750)),
        embed_dim=int(cfg.get("embed_dim", 96)), skip_dim=int(cfg.get("skip_dim", 64)),
        mid_dim=int(cfg.get("mid_dim", 64)), num_shared_layers=int(cfg.get("num_shared_layers", 3)),
        num_branch_layers=int(cfg.get("num_branch_layers", 3)), gamma=float(cfg.get("gamma", 0.5)),
        omega=float(cfg.get("omega", 0.3)), vp=float(cfg.get("vp", 8.0)), vs=float(cfg.get("vs", 4.5)),
        local_window_sec=float(cfg.get("local_window_sec", 15.0)), dropout=float(cfg.get("dropout", 0.1)),
        sparse_band=bool(cfg.get("sparse_band", True)), principle=str(cfg.get("principle", "huygens_fresnel")),
        fusion=str(cfg.get("fusion", "sum")), wave_input=str(cfg.get("wave_input", "fused")),
        refine_max=float(cfg.get("refine_max", 4.0)), time_head_drop=float(cfg.get("time_head_drop", 0.0)),
        skip_bottleneck=int(cfg.get("skip_bottleneck", 0)), refine_pool_sec=float(cfg.get("refine_pool_sec", 0.0)),
        propagation=str(cfg.get("propagation", "huygens")))


def physics_state(model):
    return {n: prm.detach().float().cpu().numpy().round(4).tolist()
            for n, prm in model.named_parameters() if ".kernel." in n}


def finetune(tag, mode, flags, model, waves, lab, rng, device, args):
    params = [prm for prm in model.parameters() if prm.requires_grad]
    lr = {"phys": args.lr_phys, "scratch": args.lr_scratch_c2f if tag == "c2f" else args.lr_scratch_sb}.get(mode, args.lr_full)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0 if mode == "phys" else 1e-4)
    model.train()
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.eval()
    pos, neg = np.flatnonzero(lab.det.to_numpy() > 0.5), np.flatnonzero(lab.det.to_numpy() < 0.5)
    n_neg = max(1, args.batch_size // 4) if len(neg) else 0
    losses = []
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / args.steps)) * min(1.0, (step + 1) / 100)
        sel = np.concatenate([rng.choice(pos, args.batch_size - n_neg), rng.choice(neg, n_neg) if n_neg else []]).astype(int)
        b = make_batch(waves, lab, sel, rng, device, args, unc_labels="unc" in flags)
        loss = c2f_loss(model, b, "plain" not in flags) if tag == "c2f" else sb_loss(tag[4:], model, b, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return float(np.mean(losses[-100:]))


def main():
    args = parse_args()
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    picks = pd.read_csv(args.picks)
    if args.max_sol > 0:
        picks = picks[picks.event.str[1:5].astype(int) < args.max_sol]
    events = event_table(picks)
    t0 = time.time()
    ev_waves, meta = build_windows(args, picks, events, np.random.default_rng(args.seed))
    meta["family"] = np.where(meta.type.isin(LF_FAMILY), "LF", "HF")
    tr_waves, tr_lab = train_pool(args, picks, events, rng)
    print(f"[mars-fs] k={args.time_scale:g} eval windows={len(ev_waves)} (P {int((meta.task == 'P').sum())}, "
          f"S {int((meta.task == 'S').sum())}, noise {int(meta.noise.sum())}); train crops={len(tr_waves)} "
          f"(noise {int((tr_lab.det < 0.5).sum())}) [{time.time() - t0:.0f}s]", flush=True)

    uniq = meta.drop_duplicates("event")[["event", "family"]]
    fold_of = {}
    for fam, g in uniq.groupby("family"):
        evs = g.event.to_numpy().copy()
        rng.shuffle(evs)
        for i, e in enumerate(evs):
            fold_of[e] = i % args.folds
    meta["fold"] = meta.event.map(fold_of)
    tr_lab["fold"] = tr_lab.event.map(lambda e: fold_of.get(e, -1))

    variants = dict(s.split("=", 1) for s in args.variants.split(",") if s)
    preds = {n: {c: np.zeros((len(meta), T), np.float32) for c in ("p", "s")} for n in variants}
    dets = {n: np.zeros(len(meta), np.float32) for n in variants}
    has_det = {}
    log = {n: [] for n in variants}
    for f in range(args.folds):
        te = np.flatnonzero(meta.fold.to_numpy() == f)
        tr_events = np.array(sorted({e for e, k in fold_of.items() if k != f}))
        if args.train_frac < 1.0:
            tr_events = rng.choice(tr_events, max(2, int(round(args.train_frac * len(tr_events)))), replace=False)
        tr = np.flatnonzero(tr_lab.event.isin(tr_events).to_numpy())
        for name, spec in variants.items():
            torch.manual_seed(args.seed + f)
            tag, mode, flags, model = load_variant(spec, device)
            phys0 = physics_state(model) if tag == "c2f" and f == 0 else None
            t1 = time.time()
            loss = finetune(tag, mode, flags, model, tr_waves[tr], tr_lab.iloc[tr].reset_index(drop=True), rng, device, args)
            with torch.no_grad():
                out = infer({name: (tag, model)}, ev_waves[te], device, 64, args.det_threshold)[name]
            preds[name]["p"][te], preds[name]["s"][te] = out["p"], out["s"]
            has_det[name] = out["det"] is not None
            if out["det"] is not None:
                dets[name][te] = out["det"]
            entry = {"fold": f, "n_train_events": len(tr_events), "n_train_crops": len(tr), "loss_tail": loss}
            if tag == "c2f" and mode == "phys":
                entry["physics_after"] = physics_state(model)
                if phys0 is not None:
                    entry["physics_before"] = phys0
            log[name].append(entry)
            print(f"  fold{f} {name:10s} train_ev={len(tr_events)} crops={len(tr)} loss={loss:.4f} "
                  f"[{time.time() - t1:.0f}s]", flush=True)
            del model
            torch.cuda.empty_cache()

    tols = [float(t) for t in args.tolerances.split(",")] + ["unc"]
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "n_windows": len(meta), "train_log": log, "results": {}}
    for name in variants:
        pred = {"p": preds[name]["p"], "s": preds[name]["s"], "det": dets[name] if has_det[name] else None}
        report["results"][name] = {}
        for gate_name, use_gate, th in (("gated_th0.3", True, args.pick_threshold), ("nogate_th0.1", False, 0.1)):
            row = {}
            for task in ("P", "S"):
                rows, picked, err = score(pred, meta, task, th, args.det_threshold, use_gate, args.time_scale)
                mrows = meta.loc[rows].reset_index(drop=True)
                row[task] = {"all": summarize(picked, err, mrows, tols, args.n_boot, rng)}
                for fam in ("LF", "HF"):
                    sel = (mrows.family == fam).to_numpy()
                    if (sel & ~mrows.noise.to_numpy()).sum() >= 10:
                        row[task][fam] = summarize(picked[sel], err[sel], mrows[sel].reset_index(drop=True),
                                                   tols, args.n_boot, rng)
            report["results"][name][gate_name] = row
            a = row["P"]["all"], row["S"]["all"]
            print(f"  {name:10s} {gate_name:12s} " + " | ".join(
                f"{t} F1 tol5={x['tol_5.0']['f1']:.3f} unc={x['tol_unc']['f1']:.3f} rec5={x['tol_5.0']['recall']:.3f} "
                f"FP={x['fp_rate_noise']:.3f} medErr={x['median_abs_err_s'] if x['median_abs_err_s'] is None else round(x['median_abs_err_s'], 1)}"
                for t, x in zip("PS", a)), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.output.with_suffix(".npz"), meta=meta.to_records(index=False),
                        **{f"{n}_{c}": v[c].astype(np.float16) for n, v in preds.items() for c in ("p", "s")})
    print(f"[done] → {args.output}", flush=True)


if __name__ == "__main__":
    main()
