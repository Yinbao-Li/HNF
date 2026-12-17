"""STEAD detection path ported to EEG (ds004504).

Mirrors the detection-only branch of ``STEADHNFPickingModel``: secondary
sources -> temporal medium density rho(t) -> shared Huygens propagation under a
causal light cone -> wavefield energy -> classification head. The P/S picking
branches are absent because resting-state EEG has no arrival-time labels; the
detection branch never needed them.

Two spatial encodings:

``trace``
    All 19 electrodes are the "components" of a single trace (the direct analog
    of STEAD's 3-component input). ``ComponentSecondarySources`` mixes them via
    its learnable cross-component matrix, and propagation runs once.

``perchan``
    Each electrode is propagated independently through shared weights (C=1),
    then a supervised aggregation head mixes the 19 resulting energy vectors.

Time-axis note: STEAD hardcodes ``t = linspace(0, 60, T)`` and
``local_window_sec=15``. An EEG epoch is 10 s, so reusing 15 s would make the
light cone cover the whole epoch and the causal mask would become vacuous. Both
the ``t`` axis and the window are therefore rescaled here.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.layers import HuygensWaveBlock
from hnf.picking_model import ComponentSecondarySources, TemporalMediumDensity


def build_time_axis(seq_len: int, epoch_sec: float, device=None) -> torch.Tensor:
    """``(T, 1)`` seconds axis for an EEG epoch. Batch with ``expand``."""
    return torch.linspace(0.0, float(epoch_sec), seq_len, device=device).unsqueeze(-1)


class ChannelAggregationHead(nn.Module):
    """Mix per-electrode wavefield energies into class logits.

    Attention pooling over electrodes plus mean/std moments, so the head can
    express both "which electrodes matter" and montage-wide summaries.
    """

    def __init__(self, embed_dim: int, n_channels: int, n_classes: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.chan_proj = nn.Linear(embed_dim, embed_dim)
        self.attn = nn.Linear(embed_dim, 1)
        self.chan_bias = nn.Parameter(torch.zeros(n_channels))
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, n_classes),
        )

    def forward(self, energy: torch.Tensor) -> torch.Tensor:
        """``energy``: ``(B, C, E)`` -> ``(B, n_classes)``."""
        h = F.gelu(self.chan_proj(self.norm(energy)))
        w = torch.softmax(self.attn(h).squeeze(-1) + self.chan_bias, dim=-1)
        pooled = torch.einsum("bc,bce->be", w, h)
        feats = torch.cat([pooled, h.mean(dim=1), h.std(dim=1)], dim=-1)
        return self.mlp(feats)


class EEGHuygensDetModel(nn.Module):
    """Detection-only Huygens classifier for EEG epochs ``(B, C, T)``.

    Args:
        n_channels: Electrode count (19 for ds004504).
        n_classes: 3 for HC/FTD/AD; binary tasks are derived from these logits.
        spatial_mode: ``trace`` or ``perchan``.
        epoch_sec: Physical epoch duration, used to build ``t``.
        local_window_sec: Light-cone temporal extent in seconds. Must be well
            below ``epoch_sec`` or the causal mask stops constraining anything.
        residual_energy: STEAD's log-total-energy skip in the scalar head. Kept
            optional because it is the most direct amplitude shortcut.
    """

    def __init__(
        self,
        n_channels: int = 19,
        n_classes: int = 3,
        embed_dim: int = 64,
        num_shared_layers: int = 2,
        spatial_mode: str = "trace",
        gamma: float = 0.5,
        omega: float = 0.3,
        wave_speed: float = 6.0,
        epoch_sec: float = 10.0,
        local_window_sec: float = 1.0,
        dropout: float = 0.25,
        sparse_band: bool = True,
        principle: str = "huygens",
        rhythm_phase: bool = True,
        medium_hidden: int = 32,
        residual_energy: bool = False,
        learnable_kernel_params: bool = True,
    ):
        super().__init__()
        if spatial_mode not in {"trace", "perchan"}:
            raise ValueError(f"spatial_mode must be trace|perchan, got {spatial_mode!r}")
        if local_window_sec >= epoch_sec:
            raise ValueError(
                f"local_window_sec={local_window_sec} >= epoch_sec={epoch_sec}: "
                "the light cone would cover the whole epoch and impose no causality"
            )
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)
        self.spatial_mode = spatial_mode
        self.epoch_sec = float(epoch_sec)
        self.local_window_sec = float(local_window_sec)
        self.embed_dim = int(embed_dim)
        self.residual_energy = bool(residual_energy)

        # Propagation operates on one trace of `prop_channels` components.
        prop_channels = self.n_channels if spatial_mode == "trace" else 1
        self.source_embed = ComponentSecondarySources(embed_dim, channels=prop_channels)
        self.medium_net = TemporalMediumDensity(channels=prop_channels, hidden=medium_hidden)

        self.shared_layers = nn.ModuleList(
            [
                HuygensWaveBlock(
                    embed_dim,
                    gamma=gamma * (0.95**i),
                    omega=omega * (1.05**i),
                    wave_speed=wave_speed,
                    causal=True,
                    distance_mode="time",
                    local_window_sec=local_window_sec,
                    dropout=dropout,
                    sparse_band=sparse_band,
                    principle=principle,
                    rhythm_phase=rhythm_phase,
                    learnable_kernel_params=learnable_kernel_params,
                )
                for i in range(int(num_shared_layers))
            ]
        )

        if spatial_mode == "trace":
            self.head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, self.n_classes),
            )
            if self.residual_energy:
                self.energy_weight = nn.Parameter(torch.zeros(self.n_classes))
        else:
            self.head = ChannelAggregationHead(
                embed_dim, self.n_channels, self.n_classes, dropout=dropout
            )

    def propagate(
        self, x: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``x``: ``(N, T, C)``, ``t``: ``(N, T, 1)`` -> ``(h_real, h_imag, rho)``."""
        rho = self.medium_net(x)
        h_real = self.source_embed(x)
        h_imag = torch.zeros_like(h_real)
        for layer in self.shared_layers:
            h_real, h_imag = layer(h_real, h_imag, t=t, rho=rho)
        return h_real, h_imag, rho

    def forward(
        self, x: torch.Tensor, t: Optional[torch.Tensor] = None, return_fields: bool = False
    ) -> dict[str, torch.Tensor]:
        """``x``: ``(B, C, T)`` as produced by ``EEGDataset``."""
        b, c, seq_len = x.shape
        if c != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {c}")
        if t is None:
            t = build_time_axis(seq_len, self.epoch_sec, device=x.device)
            t = t.unsqueeze(0).expand(b, seq_len, 1)

        if self.spatial_mode == "trace":
            # (B, C, T) -> (B, T, C): propagation expects time-major.
            h_real, h_imag, rho = self.propagate(x.transpose(1, 2), t)
            energy_t = (h_real**2 + h_imag**2).mean(dim=-1)
            wave_energy = (h_real**2 + h_imag**2).mean(dim=1)
            logits = self.head(wave_energy)
            if self.residual_energy:
                total = (h_real**2 + h_imag**2).mean(dim=(1, 2))
                logits = logits + self.energy_weight * torch.log(total + 1e-8).unsqueeze(-1)
        else:
            # Fold electrodes into the batch so weights are shared across them.
            x_flat = x.reshape(b * c, seq_len, 1)
            t_flat = t.repeat_interleave(c, dim=0)
            h_real, h_imag, rho = self.propagate(x_flat, t_flat)
            energy = (h_real**2 + h_imag**2).mean(dim=1).reshape(b, c, self.embed_dim)
            energy_t = (h_real**2 + h_imag**2).mean(dim=-1).reshape(b, c, seq_len).mean(dim=1)
            wave_energy = energy.mean(dim=1)
            logits = self.head(energy)

        out = {"logits": logits, "rho_mean": rho.mean(dim=(1, 2))}
        if return_fields:
            out.update({"energy_t": energy_t, "wave_energy": wave_energy, "rho": rho})
        return out

    def light_cone_bins(self, seq_len: int) -> int:
        """Light-cone width in samples, for sanity-checking the rescaling."""
        dt_step = self.epoch_sec / max(seq_len - 1, 1)
        return max(1, min(seq_len - 1, int(self.local_window_sec / dt_step)))
