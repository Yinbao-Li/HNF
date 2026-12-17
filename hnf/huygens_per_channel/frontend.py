# -*- coding: utf-8 -*-
"""Per-electrode Huygens front-end with shared weights.

Each electrode trace is propagated independently through a causal Green kernel
whose light cone lives on the **time axis of that trace** (``distance_mode="time"``,
``r <= c·Δt``). No inter-electrode geometry is assumed.

Weights are shared across electrodes, so any per-channel difference in the
readout ``θ_c`` comes from the signal, not from 19 separate parameter sets.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from hnf.layers import HuygensWaveBlock

# Readout components per electrode. Physical / self-supervised only —
# no label-supervised embeddings.
THETA_FEATURES: tuple[str, ...] = (
    "recon_mse",
    "env_mean",
    "env_std",
    "rho_mean",
    "rho_std",
    "phase_drift",
)


class TemporalMedium(nn.Module):
    """Non-negative medium density ρ(t) from the local waveform.

    Mirrors ``hnf.picking_model.TemporalMediumDensity``: dilated Conv1d stack so
    ρ reflects a temporal neighbourhood. A pointwise MLP on a z-scored trace
    collapses to a constant, which the downstream LayerNorm then removes,
    leaving ρ carrying no information.
    """

    def __init__(self, in_channels: int = 1, hidden: int = 32, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=2 * pad, dilation=2),
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=kernel_size, padding=pad),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (N, T, C) → ρ: (N, T, 1)."""
        return self.net(x.transpose(1, 2)).transpose(1, 2) + 1e-3


class PerChannelHuygensFrontEnd(nn.Module):
    """Shared-weight Huygens propagator applied to one electrode at a time."""

    def __init__(
        self,
        dim: int = 32,
        sample_rate: int = 128,
        n_blocks: int = 2,
        wave_speed: float = 1.0,
        gamma: float = 0.5,
        omega: float = 2.0,
        local_window_sec: float = 0.25,
        dropout: float = 0.0,
        principle: str = "huygens",
    ):
        super().__init__()
        self.dim = int(dim)
        self.sample_rate = int(sample_rate)
        self.embed = nn.Linear(1, self.dim)
        # ρ is estimated from the raw trace, as in the STEAD picking model.
        self.medium = TemporalMedium(in_channels=1)
        self.blocks = nn.ModuleList(
            [
                HuygensWaveBlock(
                    self.dim,
                    gamma=gamma,
                    omega=omega,
                    wave_speed=wave_speed,
                    causal=True,
                    distance_mode="time",
                    local_window_sec=local_window_sec,
                    learnable_kernel_params=True,
                    dropout=dropout,
                    principle=principle,
                )
                for _ in range(int(n_blocks))
            ]
        )
        self.decode = nn.Linear(self.dim, 1)

    def _time_axis(self, n: int, t: int, device, dtype) -> torch.Tensor:
        ax = torch.arange(t, device=device, dtype=dtype) / float(self.sample_rate)
        return ax.view(1, t, 1).expand(n, -1, -1)

    def forward(self, x: torch.Tensor) -> dict:
        """Propagate a batch of single-electrode traces.

        Args:
            x: ``(N, T)`` where N stacks (batch × electrodes).
        Returns:
            dict with ``recon`` ``(N,T)``, complex state and ρ(t).
        """
        if x.ndim != 2:
            raise ValueError(f"Expected (N,T), got {tuple(x.shape)}")
        n, t = x.shape
        x_in = x.unsqueeze(-1)
        h_real = self.embed(x_in)
        h_imag = torch.zeros_like(h_real)
        t_ax = self._time_axis(n, t, x.device, h_real.dtype)
        rho = self.medium(x_in)
        for blk in self.blocks:
            h_real, h_imag = blk(h_real, h_imag, t_ax, rho)
        recon = self.decode(h_real).squeeze(-1)
        return {"recon": recon, "h_real": h_real, "h_imag": h_imag, "rho": rho}


def masked_reconstruction_loss(
    model: PerChannelHuygensFrontEnd,
    x: torch.Tensor,
    mask_frac: float = 0.25,
    span: int = 8,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-supervised objective: zero out random spans, reconstruct them.

    Returns ``(loss, mask)`` where mask is True on held-out samples.
    """
    n, t = x.shape
    n_spans = max(1, int(mask_frac * t / max(span, 1)))
    mask = torch.zeros(n, t, dtype=torch.bool, device=x.device)
    starts = torch.randint(
        0, max(t - span, 1), (n, n_spans), device=x.device, generator=generator
    )
    for k in range(n_spans):
        for off in range(span):
            idx = (starts[:, k] + off).clamp(max=t - 1)
            mask.scatter_(1, idx.unsqueeze(1), True)

    x_in = x.masked_fill(mask, 0.0)
    out = model(x_in)
    diff = (out["recon"] - x) ** 2
    denom = mask.sum().clamp_min(1)
    loss = (diff * mask).sum() / denom
    return loss, mask


@torch.no_grad()
def extract_theta(
    model: PerChannelHuygensFrontEnd,
    x: torch.Tensor,
    mask_frac: float = 0.25,
    span: int = 8,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Per-electrode readout θ for one epoch.

    Args:
        x: ``(C, T)`` single epoch.
    Returns:
        ``(C, len(THETA_FEATURES))``
    """
    model.eval()
    c, t = x.shape

    n_spans = max(1, int(mask_frac * t / max(span, 1)))
    mask = torch.zeros(c, t, dtype=torch.bool, device=x.device)
    starts = torch.randint(
        0, max(t - span, 1), (c, n_spans), device=x.device, generator=generator
    )
    for k in range(n_spans):
        for off in range(span):
            idx = (starts[:, k] + off).clamp(max=t - 1)
            mask.scatter_(1, idx.unsqueeze(1), True)

    out_masked = model(x.masked_fill(mask, 0.0))
    err = ((out_masked["recon"] - x) ** 2 * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    out = model(x)
    env = torch.sqrt(out["h_real"].pow(2) + out["h_imag"].pow(2) + 1e-8).mean(dim=-1)
    rho = out["rho"].squeeze(-1)
    phase = torch.atan2(out["h_imag"].mean(dim=-1), out["h_real"].mean(dim=-1))
    drift = phase.diff(dim=1).abs().mean(dim=1) if t > 1 else torch.zeros(c, device=x.device)

    return torch.stack(
        [
            err,
            env.mean(dim=1),
            env.std(dim=1),
            rho.mean(dim=1),
            rho.std(dim=1),
            drift,
        ],
        dim=1,
    )
