#!/usr/bin/env python3
"""Envelope learning-curve test (pre-registered in docs/propagation_dynamics/NMI_ENVELOPE_LC_PREREG.md).

T2 (primary): predict each station's full envelope from all OTHER stations of the event (self term excluded).
T1 (secondary): teacher-forced next-step prediction, strictly causal.
Physics models have a handful of parameters; baselines are standard learned models.
Usage: python studies/propagation_dynamics/nmi_envelope_lc_run.py --task T2 --model P_moveout --n 64 --seed 0
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
OUT = "results/nmi_envelope_lc"
T = 100


def load(split):
    z = np.load(f"{OUT}/cache_{split}.npz")
    r = np.sqrt(z["dist_src"] ** 2 + np.maximum(z["depth"], 0)[:, None] ** 2)
    d = dict(x=z["x"], xy=z["xy"], dij=z["dist_ij"], r=r.astype(np.float32), mask=z["mask"], dt=z["dt"])
    return {k: torch.from_numpy(np.asarray(v)) for k, v in d.items()}


def subset(D, idx):
    return {k: v[idx] for k, v in D.items()}


def frac_shift(x, s):
    """x: (..., T); s: (...) shift in bins; returns y[t] = x[t - s] with linear interp, zero outside."""
    t = torch.arange(x.size(-1), dtype=x.dtype, device=x.device)
    src = t - s.unsqueeze(-1)
    i0 = torch.floor(src); w = src - i0; i0 = i0.long(); i1 = i0 + 1
    def g(i):
        valid = (i >= 0) & (i < x.size(-1))
        return torch.gather(x, -1, i.clamp(0, x.size(-1) - 1)) * valid.to(x.dtype)
    return (1 - w) * g(i0) + w * g(i1)


# ---------------------------------------------------------------- physics models
class PMoveout(nn.Module):
    """Common-source moveout: x_j(t) ~ sum_i w_ij (r_i/r_j)^n x_i(t - (r_j - r_i)/v), two velocities (P, S) mixed."""
    def __init__(self, task):
        super().__init__(); self.task = task
        self.log_vp = nn.Parameter(torch.tensor(math.log(6.0))); self.log_vs = nn.Parameter(torch.tensor(math.log(3.5)))
        self.mix = nn.Parameter(torch.tensor(0.0)); self.n = nn.Parameter(torch.tensor(1.0))
        self.log_L = nn.Parameter(torch.tensor(math.log(30.0))); self.gain = nn.Parameter(torch.tensor(1.0))
        self.w_self = nn.Parameter(torch.tensor(0.9)); self.bias = nn.Parameter(torch.tensor(0.0))
    def forward(self, B):
        x, r, dij, m, dt = B["x"], B["r"], B["dij"], B["mask"], B["dt"]
        b, N, _ = x.shape
        ri, rj = r.unsqueeze(2), r.unsqueeze(1)                                  # [b,i,j]
        pair = m.unsqueeze(2) & m.unsqueeze(1) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
        logw = -dij / self.log_L.exp(); logw = logw.masked_fill(~pair, -1e9)
        w = torch.softmax(logw, dim=1) * pair.any(1, keepdim=True).float()      # normalise over sources i
        sc = (ri.clamp_min(1) / rj.clamp_min(1)) ** self.n
        a = torch.sigmoid(self.mix); out = 0
        for v, frac in ((self.log_vp.exp(), a), (self.log_vs.exp(), 1 - a)):
            lag = (rj - ri) / v / dt.view(-1, 1, 1)                              # bins, [b,i,j]
            if self.task == "T1":
                lag = lag - 1.0                                                  # predicting t+1 from <= t
                lag = lag.clamp_min(0.0)                                         # never use the future
            xs = frac_shift(x.unsqueeze(2).expand(b, N, N, T), lag)              # [b,i,j,t] = x_i(t - lag_ij)
            out = out + frac * (w.unsqueeze(-1) * sc.unsqueeze(-1) * xs).sum(1)
        if self.task == "T2":
            return F.softplus(self.gain * out + self.bias)
        return F.softplus(self.w_self * x + self.gain * out + self.bias)[:, :, :-1]


class PInterstation(nn.Module):
    """Repo Huygens inter-station prior K_H: amp 1/(d+eps) exp(-gamma d^2), lag d_ij/c (learnable gamma, c)."""
    def __init__(self, task):
        super().__init__(); self.task = task
        self.log_gamma = nn.Parameter(torch.tensor(math.log(1e-4))); self.log_c = nn.Parameter(torch.tensor(math.log(6.0)))
        self.w_nb = nn.Parameter(torch.tensor(1.0)); self.w_self = nn.Parameter(torch.tensor(0.9)); self.bias = nn.Parameter(torch.tensor(0.0))
    def forward(self, B):
        x, dij, m, dt = B["x"], B["dij"], B["mask"], B["dt"]
        b, N, _ = x.shape
        pair = m.unsqueeze(2) & m.unsqueeze(1) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
        amp = 1.0 / (dij + 1.0) * torch.exp(-self.log_gamma.exp() * dij ** 2) * pair.float()
        lag = dij / self.log_c.exp() / dt.view(-1, 1, 1)
        if self.task == "T1":
            lag = (lag - 1.0).clamp_min(0.0)
        xs = frac_shift(x.unsqueeze(2).expand(b, N, N, T), lag)
        agg = (amp.unsqueeze(-1) * xs).sum(1)
        if self.task == "T2":
            return F.softplus(self.w_nb * agg * 10 + self.bias)
        return F.softplus(self.w_self * x + self.w_nb * agg * 10 + self.bias)[:, :, :-1]


# ---------------------------------------------------------------- T2 baselines
class IDW(nn.Module):
    def __init__(self, nearest=False):
        super().__init__(); self.nearest = nearest; self.dummy = nn.Parameter(torch.zeros(()))
    def forward(self, B):
        x, dij, m = B["x"], B["dij"], B["mask"]; N = x.size(1)
        pair = m.unsqueeze(2) & m.unsqueeze(1) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
        if self.nearest:
            dd = dij.masked_fill(~pair, 1e9); w = F.one_hot(dd.argmin(1), N).transpose(1, 2).float() * pair.float()
        else:
            w = pair.float() / (dij + 1.0) ** 2
            w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
        return (w.unsqueeze(-1) * x.unsqueeze(2)).sum(1) + 0 * self.dummy


class NP(nn.Module):
    """Black-box set model: encode each observed station (envelope + relative geometry), attention-pool by target."""
    def __init__(self, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(T + 5, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.score = nn.Sequential(nn.Linear(h + 5, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        self.dec = nn.Sequential(nn.Linear(h + 1, h), nn.GELU(), nn.Linear(h, T))
    def forward(self, B):
        x, xy, r, dij, m = B["x"], B["xy"], B["r"], B["dij"], B["mask"]; b, N, _ = x.shape
        rel = (xy.unsqueeze(2) - xy.unsqueeze(1)) / 100.0                                  # [b,i,j,2]
        geo = torch.cat([rel, (r / 100).unsqueeze(2).expand(b, N, N).unsqueeze(-1), (r / 100).unsqueeze(1).expand(b, N, N).unsqueeze(-1),
                         (dij / 100).unsqueeze(-1)], -1)                                    # [b,i,j,5]
        inp = torch.cat([x.unsqueeze(2).expand(b, N, N, T), geo], -1)
        hcode = self.enc(inp)                                                               # [b,i,j,h]
        pair = m.unsqueeze(2) & m.unsqueeze(1) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
        s = self.score(torch.cat([hcode, geo], -1)).squeeze(-1).masked_fill(~pair, -1e9)
        a = torch.softmax(s, 1) * pair.float()
        pooled = (a.unsqueeze(-1) * hcode).sum(1)                                           # [b,j,h]
        return F.softplus(self.dec(torch.cat([pooled, (r / 100).unsqueeze(-1)], -1)))


# ---------------------------------------------------------------- T1 baselines
class Persist(nn.Module):
    def __init__(self):
        super().__init__(); self.dummy = nn.Parameter(torch.zeros(()))
    def forward(self, B):
        return B["x"][:, :, :-1] + 0 * self.dummy


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__(); self.pad = (k - 1) * d; self.c = nn.Conv1d(cin, cout, k, dilation=d)
    def forward(self, x):
        return self.c(F.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    def __init__(self, h=32, graph=False):
        super().__init__(); self.graph = graph
        self.c1 = CausalConv(1, h, 4, 1); self.c2 = CausalConv(h, h, 4, 2)
        if graph:
            self.edge = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
            self.out = nn.Conv1d(2 * h, 1, 1)
        else:
            self.out = nn.Conv1d(h, 1, 1)
    def forward(self, B):
        x, m, dij = B["x"], B["mask"], B["dij"]; b, N, _ = x.shape
        h = F.gelu(self.c2(F.gelu(self.c1(x.reshape(b * N, 1, T)))))                       # causal features at t (uses <= t)
        if self.graph:
            hh = h.view(b, N, -1, T)
            pair = m.unsqueeze(2) & m.unsqueeze(1) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
            w = torch.sigmoid(self.edge((dij / 100).unsqueeze(-1))).squeeze(-1) * pair.float()
            w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
            nb = torch.einsum("bij,bict->bjct", w, hh)
            h = torch.cat([hh, nb], 2).view(b * N, -1, T)
        y = F.softplus(self.out(h)).view(b, N, T)
        return y[:, :, :-1]                                                               # value at t predicts x(t+1)


class HuygensAlphaRepo(nn.Module):
    """Phase-1 repo model K_H ⊙ alpha (static alpha), teacher-forced next step."""
    def __init__(self):
        super().__init__()
        from hnf.huygens_deviation.model import HuygensDeviationOperator
        self.m = HuygensDeviationOperator(mode="huygens_alpha", alpha_mode="static")
    def forward(self, B):
        o = self.m(B["x"], B["dij"], B["r"], B["dt"], B["mask"], B["xy"])
        return o["pred_next"]


MODELS = {"T2": {"P_moveout": lambda: PMoveout("T2"), "P_interstation": lambda: PInterstation("T2"),
                 "IDW": lambda: IDW(False), "nearest": lambda: IDW(True), "NP": NP},
          "T1": {"P_moveout": lambda: PMoveout("T1"), "P_interstation": lambda: PInterstation("T1"),
                 "persist": Persist, "TCN": lambda: TCN(graph=False), "GNN": lambda: TCN(graph=True),
                 "huygens_alpha_repo": HuygensAlphaRepo}}
NO_TRAIN = {"IDW", "nearest", "persist"}


def loss_fn(task, pred, B):
    m = B["mask"].float().unsqueeze(-1)
    tgt = B["x"] if task == "T2" else B["x"][:, :, 1:]
    se = (pred - tgt) ** 2 * m
    per_event = se.sum((1, 2)) / (m.sum((1, 2)) * tgt.size(-1)).clamp_min(1)
    return per_event.mean(), per_event


def evaluate(model, task, D, bs=64):
    model.eval(); tot = []
    with torch.no_grad():
        for s in range(0, len(D["x"]), bs):
            B = subset(D, slice(s, s + bs)); tot.append(loss_fn(task, model(B), B)[1])
    return float(torch.cat(tot).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task"); ap.add_argument("--model"); ap.add_argument("--n", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--max-epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(1000 + a.seed)
    tr, va, te = load("train"), load("val"), load("test")
    idx = torch.from_numpy(np.sort(rng.choice(len(tr["x"]), a.n, replace=False)))
    tr = subset(tr, idx)
    model = MODELS[a.task][a.model]()
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    t0 = time.time(); best = evaluate(model, a.task, va); best_state = {k: v.clone() for k, v in model.state_dict().items()}; ep_best = 0
    if a.model not in NO_TRAIN:
        phys = a.model.startswith("P_")
        opt = torch.optim.Adam(model.parameters(), lr=1e-2 if phys else 1e-3)
        bs = min(32, a.n); bad = 0
        for ep in range(1, a.max_epochs + 1):
            model.train(); perm = torch.randperm(a.n)
            for s in range(0, a.n, bs):
                B = subset(tr, perm[s:s + bs]); l, _ = loss_fn(a.task, model(B), B)
                opt.zero_grad(); l.backward(); opt.step()
            v = evaluate(model, a.task, va)
            if v < best - 1e-6:
                best, bad, ep_best = v, 0, ep; best_state = {k: x.clone() for k, x in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience: break
    model.load_state_dict(best_state)
    res = dict(task=a.task, model=a.model, n=a.n, seed=a.seed, nparam=int(nparam), val_mse=best, test_mse=evaluate(model, a.task, te),
               best_epoch=ep_best, sec=round(time.time() - t0, 1))
    if a.model.startswith("P_"):
        res["params"] = {k: float(v.detach()) for k, v in model.named_parameters()}
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    json.dump(res, open(f"{OUT}/runs/{a.task}_{a.model}_n{a.n}_s{a.seed}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "params"}))


if __name__ == "__main__":
    main()
