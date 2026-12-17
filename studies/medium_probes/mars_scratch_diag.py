#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Why does the c2f architecture not learn Mars picks from scratch? One fold, logged training dynamics.

Same data / batches as studies/medium_probes/mars_fewshot.py (design split, fold 0). Per config logs every --log-every steps:
total loss, pick BCE, mean max-probability on positive and noise crops, and grad norms of the main blocks;
at the end the fold-0 F1 (no det gate, th 0.1, MQS-uncertainty tolerance).

  python studies/medium_probes/mars_scratch_diag.py --configs base,lr2e-3,sum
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

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hnf.picking_coarse_to_fine import build_c2f_picker  # noqa: E402
from studies.medium_probes.eval_mars import LF_FAMILY, build_windows, event_table, infer, score, summarize  # noqa: E402
from studies.medium_probes.mars_fewshot import _rebuild_c2f, c2f_loss, make_batch, train_pool  # noqa: E402

CKPT = "outputs/stead_c2f_imp_RSP/last.pt"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configs", default="base,lr2e-3,sum,steps6k")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--output", type=Path, default=Path("outputs/mars/fix/scratch_diag.json"))
    a = p.parse_args()
    # fixed mars_fewshot defaults
    for k, v in dict(picks=Path("data/mars/mqs_v14_picks.csv"), wave_dir=Path("data/mars/wave_long"), qualities="A,B,C",
                     band="0.1,9", family_band=True, time_scale=3.0, pick_min=10.0, pick_max=45.0, noise_gap=30.0,
                     crop_min=5.0, crop_max=55.0, crops_per_pick=8, noise_per_event=4, folds=5, batch_size=32,
                     label_sigma=1.0, refine_sigma=0.5, det_threshold=0.5, seed=0, max_sol=1000).items():
        setattr(a, k, v)
    return a


def build(cfg_name, cfg, device):
    kw = {}
    if cfg_name == "sum":
        kw["fusion"] = "sum"
    m = _rebuild_c2f(cfg, build_c2f_picker)
    if kw:
        m = build_c2f_picker(**{**dict(fusion=str(cfg.get("fusion")), wave_input=str(cfg.get("wave_input")),
                                       refine_max=float(cfg.get("refine_max")), time_head_drop=float(cfg.get("time_head_drop")),
                                       skip_bottleneck=int(cfg.get("skip_bottleneck")),
                                       refine_pool_sec=float(cfg.get("refine_pool_sec"))), **kw})
    return m.to(device)


def grad_norms(model):
    out = {}
    for blk in ("encoder", "shared", "p_layers", "p_wave_head", "p_time_head", "p_skip_head", "det_head"):
        g = [p.grad.norm() for n, p in model.named_parameters() if n.startswith(blk + ".") and p.grad is not None]
        out[blk] = float(torch.stack(g).norm()) if g else 0.0
    return out


def main():
    a = parse_args()
    dev = torch.device("cuda")
    rng = np.random.default_rng(a.seed)
    picks = pd.read_csv(a.picks)
    picks = picks[picks.event.str[1:5].astype(int) < a.max_sol]
    events = event_table(picks)
    ev_w, meta = build_windows(a, picks, events, np.random.default_rng(a.seed))
    meta["family"] = np.where(meta.type.isin(LF_FAMILY), "LF", "HF")
    tr_w, tr_lab = train_pool(a, picks, events, rng)
    uniq = meta.drop_duplicates("event")[["event", "family"]]
    fold_of = {}
    for fam, g in uniq.groupby("family"):
        evs = g.event.to_numpy().copy()
        rng.shuffle(evs)
        for i, e in enumerate(evs):
            fold_of[e] = i % a.folds
    meta["fold"] = meta.event.map(fold_of)
    te = np.flatnonzero(meta.fold.to_numpy() == 0)
    tr_events = {e for e, k in fold_of.items() if k != 0}
    tr = np.flatnonzero(tr_lab.event.isin(tr_events).to_numpy())
    waves, lab = tr_w[tr], tr_lab.iloc[tr].reset_index(drop=True)
    cfg = torch.load(CKPT, map_location="cpu", weights_only=False)["args"]
    pos, neg = np.flatnonzero(lab.det.to_numpy() > 0.5), np.flatnonzero(lab.det.to_numpy() < 0.5)
    report = {}
    for name in a.configs.split(","):
        torch.manual_seed(0)
        brng = np.random.default_rng(1)
        model = build(name, cfg, dev)
        lr = 2e-3 if name == "lr2e-3" else 5e-4
        steps = 6000 if name == "steps6k" else a.steps
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        hist = []
        t0 = time.time()
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps)) * min(1.0, (step + 1) / 100)
            sel = np.concatenate([brng.choice(pos, 24), brng.choice(neg, 8)]).astype(int)
            b = make_batch(waves, lab, sel, brng, dev, a)
            loss = c2f_loss(model, b, noise_terms=False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step % a.log_every == 0 or step == steps - 1:
                gn = grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % a.log_every == 0 or step == steps - 1:
                with torch.no_grad():
                    t = torch.linspace(0.0, 60.0, 6000, device=dev).view(1, 6000, 1).expand(b["x"].size(0), -1, -1)
                    o = model(b["x"], t)
                    pp = torch.sigmoid(o["p"].float()).amax(-1)
                    ss = torch.sigmoid(o["s"].float()).amax(-1)
                    ev = b["det"] > 0.5
                    pw = torch.sigmoid(o["p_wave"].float()).amax(-1)
                row = {"step": step, "loss": float(loss), "pmax_ev": float(pp[ev].mean()), "smax_ev": float(ss[ev].mean()),
                       "pmax_nz": float(pp[~ev].mean()), "pwave_max_ev": float(pw[ev].mean()),
                       "pref_std": float(o["p_ref"].float().std()), "grad": gn}
                hist.append(row)
                print(f"[{name}] step {step:5d} loss {row['loss']:.3f} pmax ev {row['pmax_ev']:.3f} nz {row['pmax_nz']:.3f} "
                      f"smax ev {row['smax_ev']:.3f} pwave {row['pwave_max_ev']:.3f} ref_std {row['pref_std']:.2f} | "
                      + " ".join(f"{k}={v:.2e}" for k, v in gn.items()), flush=True)
        model.eval()
        with torch.no_grad():
            out = infer({name: ("c2f", model)}, ev_w[te], dev, 64, a.det_threshold)[name]
        pred = {"p": np.zeros((len(meta), 6000), np.float32), "s": np.zeros((len(meta), 6000), np.float32), "det": None}
        pred["p"][te], pred["s"][te] = out["p"], out["s"]
        res = {}
        mte = meta.iloc[te]
        for task in ("P", "S"):
            sub = {"p": pred["p"][te], "s": pred["s"][te], "det": None}
            rows, picked, err = score(sub, mte.reset_index(drop=True), task, 0.1, 0.5, False, a.time_scale)
            mrows = mte.reset_index(drop=True).loc[rows].reset_index(drop=True)
            res[task] = summarize(picked, err, mrows, [5.0, "unc"], 50, rng)["tol_unc"]["f1"]
        print(f"[{name}] fold0 F1(unc, nogate th0.1) P={res['P']:.3f} S={res['S']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        report[name] = {"hist": hist, "f1": res}
        a.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
