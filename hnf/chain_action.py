# -*- coding: utf-8 -*-
"""Joint-chain action heads: ordered propagation along the kinematic chain.

Idea
----
A multi-joint action is treated as a field on the joint index j = 0..J-1
(base → tip). A causal wave block (Huygens or free kernel) proposes an
action along that chain; a small MLP/CNN then applies a *bounded* residual
gated by the proposal (propose–refine), mirroring the seismic picker.

This is the VLA-facing Direction-1 prototype: offline behaviour cloning of
short action chunks from proprioception (+ optional F/T), no vision yet.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.layers import FreeKernelWaveBlock, HuygensWaveBlock


class MLPActionHead(nn.Module):
    """Flattened history → action chunk. No joint-chain structure."""

    def __init__(self, hist: int, j: int, g: int, act: int, hidden: int = 256):
        super().__init__()
        self.j, self.act = j, act
        in_dim = hist * (j * 3 + g)
        out_dim = act * (j + 2)  # Δq per joint + Δgrip(2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, joint_hist, global_hist):
        # joint_hist: (B,T,J,3), global_hist: (B,T,G)
        b = joint_hist.size(0)
        x = torch.cat([joint_hist.reshape(b, -1), global_hist.reshape(b, -1)], dim=-1)
        y = self.net(x)
        dq = y[:, : self.act * self.j].view(b, self.act, self.j)
        dg = y[:, self.act * self.j :].view(b, self.act, 2)
        return {"action_dq": dq, "action_grip": dg, "propose_dq": dq, "refine_dq": dq * 0}


class JointTransformerActionHead(nn.Module):
    """Per-joint tokens with temporal pool + self-attention (no chain causality)."""

    def __init__(self, hist: int, j: int, g: int, act: int, dim: int = 64, layers: int = 2):
        super().__init__()
        self.j, self.act, self.dim = j, act, dim
        self.joint_in = nn.Linear(3 * hist, dim)
        self.global_in = nn.Linear(g * hist, dim)
        enc = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Linear(dim, act)
        self.grip = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, act * 2))

    def forward(self, joint_hist, global_hist):
        b, t, j, _ = joint_hist.shape
        tok = self.joint_in(joint_hist.permute(0, 2, 1, 3).reshape(b, j, -1))  # (B,J,D)
        g = self.global_in(global_hist.reshape(b, -1)).unsqueeze(1).expand(-1, j, -1)
        h = self.enc(tok + g)
        dq = self.head(h).transpose(1, 2)  # (B,A,J)
        dg = self.grip(h.mean(1)).view(b, self.act, 2)
        return {"action_dq": dq, "action_grip": dg, "propose_dq": dq, "refine_dq": dq * 0}


class ChainPropagateActionHead(nn.Module):
    """Causal propagation along joints (base→tip) + propose–refine fusion.

    Parameters
    ----------
    propagation : "huygens" | "free" | "none"
        none = skip wave block (joint MLP only), for structure ablation.
    fusion : "sum" | "propose_refine"
    """

    def __init__(
        self,
        hist: int,
        j: int = 7,
        g: int = 8,
        act: int = 25,
        dim: int = 64,
        num_layers: int = 2,
        propagation: str = "huygens",
        fusion: str = "propose_refine",
        refine_max: float = 1.0,
        wave_speed: float = 2.0,
    ):
        super().__init__()
        if propagation not in {"huygens", "free", "none"}:
            raise ValueError(propagation)
        if fusion not in {"sum", "propose_refine"}:
            raise ValueError(fusion)
        self.j, self.act, self.dim = j, act, dim
        self.propagation = propagation
        self.fusion = fusion
        self.refine_max = float(refine_max)

        self.temp_joint = nn.Sequential(
            nn.Conv1d(3, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.temp_global = nn.Sequential(
            nn.Conv1d(g, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.joint_proj = nn.Linear(32 + 32, dim)

        self.blocks = nn.ModuleList()
        if propagation != "none":
            # joint index as the propagation axis; unit spacing in "seconds"
            for i in range(num_layers):
                if propagation == "free":
                    self.blocks.append(FreeKernelWaveBlock(dim=dim, window_bins=j, dropout=0.05))
                else:
                    self.blocks.append(
                        HuygensWaveBlock(
                            dim=dim,
                            gamma=0.4 * (0.95 ** i),
                            omega=0.5 * (1.05 ** i),
                            wave_speed=wave_speed,
                            causal=True,
                            distance_mode="time",
                            local_window_sec=float(j),  # full chain
                            learnable_kernel_params=True,
                            dropout=0.05,
                            sparse_band=False,
                            principle="huygens_fresnel",
                        )
                    )

        self.propose = nn.Linear(dim, act)
        self.refine = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, act),
        )
        self.grip = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, act * 2))
        # fixed joint coordinates for distance mode "time"
        t = torch.arange(j, dtype=torch.float32).view(1, j, 1)
        self.register_buffer("t_joint", t, persistent=False)

    def forward(self, joint_hist, global_hist):
        b, t, j, _ = joint_hist.shape
        # per-joint temporal encode
        jj = joint_hist.permute(0, 2, 3, 1).reshape(b * j, 3, t)
        jfeat = self.temp_joint(jj).squeeze(-1).view(b, j, -1)  # (B,J,32)
        gfeat = self.temp_global(global_hist.transpose(1, 2)).squeeze(-1)  # (B,32)
        gfeat = gfeat.unsqueeze(1).expand(-1, j, -1)
        h_real = self.joint_proj(torch.cat([jfeat, gfeat], dim=-1))
        h_imag = torch.zeros_like(h_real)
        rho = torch.ones(b, j, 1, device=h_real.device)
        tt = self.t_joint.expand(b, -1, -1)
        for blk in self.blocks:
            h_real, h_imag = blk(h_real, h_imag, t=tt, rho=rho)

        prop = self.propose(h_real)          # (B,J,A)
        ref = self.refine(h_real)            # (B,J,A)
        if self.fusion == "propose_refine":
            r = self.refine_max
            gate = torch.sigmoid(prop)
            out = prop + gate * r * torch.tanh(ref / r)
        else:
            out = prop + ref
        dq = out.transpose(1, 2)  # (B,A,J)
        dg = self.grip(h_real.mean(1)).view(b, self.act, 2)
        return {
            "action_dq": dq,
            "action_grip": dg,
            "propose_dq": prop.transpose(1, 2),
            "refine_dq": ref.transpose(1, 2),
        }


class TemporalPropagateActionHead(nn.Module):
    """Causal propagation along future time (the action sequence), joints as channels.

    History is pooled to a context that is broadcast onto a length-`act` token
    sequence. A causal wave block (Huygens / free) or a causal Transformer then
    proposes Δq at each future step; propose–refine bounds the residual.
    """

    def __init__(
        self,
        hist: int,
        j: int = 7,
        g: int = 8,
        act: int = 100,
        dim: int = 64,
        num_layers: int = 2,
        propagation: str = "huygens",
        fusion: str = "propose_refine",
        refine_max: float = 1.0,
        dt: float = 0.02,
    ):
        super().__init__()
        if propagation not in {"huygens", "free", "transformer"}:
            raise ValueError(propagation)
        self.j, self.act, self.propagation, self.fusion = j, act, propagation, fusion
        self.refine_max = float(refine_max)
        in_ch = j * 3 + g
        self.hist_enc = nn.Sequential(
            nn.Conv1d(in_ch, dim, 5, padding=2), nn.GELU(),
            nn.Conv1d(dim, dim, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.step = nn.Parameter(torch.randn(1, act, dim) * 0.02)
        self.blocks = nn.ModuleList()
        if propagation == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=4, dim_feedforward=dim * 2, batch_first=True, dropout=0.1
            )
            self.tr = nn.TransformerEncoder(layer, num_layers=num_layers)
            mask = torch.triu(torch.ones(act, act), diagonal=1).bool()
            self.register_buffer("causal_mask", mask, persistent=False)
        else:
            self.tr = None
            dur = float(act) * float(dt)
            for i in range(num_layers):
                if propagation == "free":
                    self.blocks.append(FreeKernelWaveBlock(dim=dim, window_bins=min(act, 64), dropout=0.05))
                else:
                    self.blocks.append(
                        HuygensWaveBlock(
                            dim=dim,
                            gamma=0.4 * (0.95 ** i),
                            omega=0.4,
                            wave_speed=1.0,
                            causal=True,
                            distance_mode="time",
                            local_window_sec=min(2.0, dur),
                            learnable_kernel_params=True,
                            dropout=0.05,
                            sparse_band=False,
                            principle="huygens_fresnel",
                        )
                    )
        self.propose = nn.Linear(dim, j)
        self.refine = nn.Linear(dim, j)
        self.grip = nn.Linear(dim, 2)
        t = (torch.arange(act, dtype=torch.float32) * dt).view(1, act, 1)
        self.register_buffer("t_step", t, persistent=False)

    def forward(self, joint_hist, global_hist):
        b, t, j, _ = joint_hist.shape
        x = torch.cat([joint_hist.reshape(b, t, j * 3), global_hist], dim=-1).transpose(1, 2)
        ctx = self.hist_enc(x).squeeze(-1)  # (B,D)
        h_real = ctx.unsqueeze(1) + self.step
        h_imag = torch.zeros_like(h_real)
        if self.tr is not None:
            h_real = self.tr(h_real, mask=self.causal_mask)
        else:
            rho = torch.ones(b, self.act, 1, device=h_real.device)
            tt = self.t_step.expand(b, -1, -1)
            for blk in self.blocks:
                h_real, h_imag = blk(h_real, h_imag, t=tt, rho=rho)
        prop = self.propose(h_real)
        ref = self.refine(h_real)
        if self.fusion == "propose_refine":
            r = self.refine_max
            out = prop + torch.sigmoid(prop) * r * torch.tanh(ref / r)
        else:
            out = prop + ref
        return {
            "action_dq": out,
            "action_grip": self.grip(h_real),
            "propose_dq": prop,
            "refine_dq": ref,
        }


def build_action_head(name: str, hist: int, j: int, g: int, act: int, **kw) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return MLPActionHead(hist, j, g, act, hidden=kw.get("hidden", 256))
    if name == "jtr":
        return JointTransformerActionHead(hist, j, g, act, dim=kw.get("dim", 64), layers=kw.get("layers", 2))
    if name in {"huygens", "free", "none"}:
        return ChainPropagateActionHead(
            hist, j, g, act,
            dim=kw.get("dim", 64),
            num_layers=kw.get("layers", 2),
            propagation=name,
            fusion=kw.get("fusion", "propose_refine"),
            refine_max=kw.get("refine_max", 1.0),
            wave_speed=kw.get("wave_speed", 2.0),
        )
    if name in {"thuygens", "tfree", "ttr"}:
        prop = {"thuygens": "huygens", "tfree": "free", "ttr": "transformer"}[name]
        return TemporalPropagateActionHead(
            hist, j, g, act,
            dim=kw.get("dim", 64),
            num_layers=kw.get("layers", 2),
            propagation=prop,
            fusion=kw.get("fusion", "propose_refine"),
            refine_max=kw.get("refine_max", 1.0),
        )
    raise ValueError(f"unknown action head {name}")
