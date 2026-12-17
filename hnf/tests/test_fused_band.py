#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Correctness + speed check: fused Triton band apply vs reference PyTorch path.

  python hnf/tests/test_fused_band.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf import fused_band


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def op_test(device, has_rho: bool):
    torch.manual_seed(0)
    B, N, D, W = 2, 300, 96, 90
    h = torch.randn(B, N, D, dtype=torch.complex64, device=device, requires_grad=True)
    coef = torch.randn(W, dtype=torch.complex64, device=device, requires_grad=True)
    lags = torch.arange(1, W + 1, device=device, dtype=torch.float32) * 0.08
    rho = (torch.rand(B, N, 1, device=device) * 2).requires_grad_(has_rho) if has_rho else None
    g = torch.randn(B, N, D, dtype=torch.complex64, device=device)

    outs, grads = [], []
    for fn in (fused_band.band_apply, fused_band.band_apply_reference):
        for t in (h, coef, rho):
            if t is not None and t.grad is not None:
                t.grad = None
        y = fn(h, coef, lags, rho)
        (y.real * g.real + y.imag * g.imag).sum().backward()
        outs.append(y.detach())
        grads.append([t.grad.clone() for t in (h, coef, rho) if t is not None])
    names = ["h", "coef"] + (["rho"] if has_rho else [])
    print(f"[op rho={has_rho}] out rel={rel(outs[0], outs[1]):.2e}  " + "  ".join(
        f"d{n} rel={rel(a, b):.2e}" for n, a, b in zip(names, grads[0], grads[1])
    ))


def model_test(device, ckpt: Path):
    from common.sweep_stead_c2f_threshold import load_model

    model, _, _ = load_model(ckpt, device)
    model.eval()
    torch.manual_seed(1)
    x = torch.randn(2, 6000, 3, device=device)
    res = {}
    for flag in (True, False):
        fused_band.set_enabled(flag)
        model.zero_grad(set_to_none=True)
        out = model(x)
        loss = out["p"].sigmoid().mean() + out["s"].sigmoid().mean() + out["det"].mean()
        loss.backward()
        res[flag] = (
            {k: out[k].detach().clone() for k in ("p", "s", "det")},
            {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
        )
    fused_band.set_enabled(True)
    (of, gf), (orf, gr) = res[True], res[False]
    for k in ("p", "s", "det"):
        print(f"[model] {k} rel={rel(of[k], orf[k]):.2e}")
    worst = sorted(((rel(gf[n], gr[n]), n) for n in gr if gr[n].abs().max() > 0), reverse=True)
    print(f"[model] grads compared={len(worst)}  worst rel={worst[0][0]:.2e} ({worst[0][1]})")
    for r, n in worst[:5]:
        print(f"         {r:.2e}  {n}")
    return model


@torch.no_grad()
def speed_test(model, device, bs_list=(1, 4, 16)):
    for bs in bs_list:
        x = torch.randn(bs, 6000, 3, device=device)
        row = []
        for flag in (True, False):
            fused_band.set_enabled(flag)
            try:
                for _ in range(5):
                    model(x)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    model(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) / 20 * 1000
                row.append(f"{'fused' if flag else 'ref':5s} {ms:8.2f} ms/batch {ms/bs:7.3f} ms/trace")
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                row.append(f"{'fused' if flag else 'ref':5s} OOM")
        print(f"[speed bs={bs:2d}] " + " | ".join(row))
    fused_band.set_enabled(True)


def main():
    device = torch.device("cuda")
    op_test(device, has_rho=False)
    op_test(device, has_rho=True)
    model = model_test(device, _REPO / "outputs/stead_c2f_750_v3/best.pt")
    speed_test(model, device)


if __name__ == "__main__":
    main()
