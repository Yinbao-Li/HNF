# -*- coding: utf-8 -*-
"""Sequential scalar Riccati recursion as one Triton kernel (forward + adjoint backward).

    P_0 = p0,  P_{t+1} = a² P_t r_t / (P_t + r_t) + q        r: (B, T, G); a, q, p0: (G,)

One thread per (b, g) runs the T steps; the backward pass runs the adjoint recursion in reverse.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

_BLOCK = 128

if _HAS_TRITON:

    @triton.jit
    def _riccati_fwd(r_ptr, a_ptr, q_ptr, p0_ptr, p_ptr, NBG, T, G, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NBG
        b = offs // G
        g = offs % G
        base = b * T * G + g
        a = tl.load(a_ptr + g, mask=mask, other=1.0)
        q = tl.load(q_ptr + g, mask=mask, other=0.0)
        p = tl.load(p0_ptr + g, mask=mask, other=1.0)
        a2 = a * a
        for t in range(T):
            tl.store(p_ptr + base + t * G, p, mask=mask)
            r = tl.load(r_ptr + base + t * G, mask=mask, other=1.0)
            p = a2 * p * r / (p + r) + q

    @triton.jit
    def _riccati_bwd(gp_ptr, r_ptr, p_ptr, a_ptr, gr_ptr, ga_ptr, gq_ptr, gp0_ptr, NBG, T, G,
                     BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NBG
        b = offs // G
        g = offs % G
        base = b * T * G + g
        a = tl.load(a_ptr + g, mask=mask, other=1.0)
        a2 = a * a
        lam = tl.load(gp_ptr + base + (T - 1) * G, mask=mask, other=0.0)
        tl.store(gr_ptr + base + (T - 1) * G, lam * 0.0, mask=mask)
        ga = lam * 0.0
        gq = lam * 0.0
        for k in range(T - 1):
            t = T - 2 - k
            p = tl.load(p_ptr + base + t * G, mask=mask, other=1.0)
            r = tl.load(r_ptr + base + t * G, mask=mask, other=1.0)
            s = p + r
            inv2 = 1.0 / (s * s)
            tl.store(gr_ptr + base + t * G, lam * a2 * p * p * inv2, mask=mask)
            ga += lam * 2.0 * a * p * r / s
            gq += lam
            lam = tl.load(gp_ptr + base + t * G, mask=mask, other=0.0) + lam * a2 * r * r * inv2
        tl.store(ga_ptr + offs, ga, mask=mask)
        tl.store(gq_ptr + offs, gq, mask=mask)
        tl.store(gp0_ptr + offs, lam, mask=mask)


class _Riccati(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, a, q, p0):
        r = r.contiguous()
        bsz, t, g = r.shape
        p = torch.empty_like(r)
        nbg = bsz * g
        _riccati_fwd[(triton.cdiv(nbg, _BLOCK),)](r, a.contiguous(), q.contiguous(), p0.contiguous(), p,
                                                  nbg, t, g, BLOCK=_BLOCK)
        ctx.save_for_backward(r, p, a)
        return p

    @staticmethod
    def backward(ctx, gp):
        r, p, a = ctx.saved_tensors
        bsz, t, g = r.shape
        nbg = bsz * g
        gr = torch.empty_like(r)
        ga = torch.empty(nbg, device=r.device, dtype=r.dtype)
        gq = torch.empty_like(ga)
        gp0 = torch.empty_like(ga)
        _riccati_bwd[(triton.cdiv(nbg, _BLOCK),)](gp.contiguous(), r, p, a.contiguous(), gr, ga, gq, gp0,
                                                  nbg, t, g, BLOCK=_BLOCK)
        return gr, ga.view(bsz, g).sum(0), gq.view(bsz, g).sum(0), gp0.view(bsz, g).sum(0)


def can_use(r: torch.Tensor) -> bool:
    return _HAS_TRITON and r.is_cuda and r.dtype == torch.float32


def riccati_prior_fused(r, a, q, p0):
    return _Riccati.apply(r, a, q, p0)
