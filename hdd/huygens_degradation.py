#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Huygens physical-degradation diffusion (new paper; not TGRS).

Forward styles:
  markov: h ← (1-α)h + α H(h) + σ_k ε
  sde:    Euler–Maruyama of  dh = α(H(h)-h) dt + σ(t) dW
           h ← h + α(H(h)-h) Δt + σ(t) √Δt ε,  Δt=1/T

Reverse: x0-prediction on local window (encode → reverse).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.layers import HuygensWaveBlock


class WaveformToField(nn.Module):
    """(B, T, C) → coarse complex field (B, N, D); imag init 0."""

    def __init__(self, fine_len: int = 6000, coarse_len: int = 750, in_ch: int = 3, dim: int = 32):
        super().__init__()
        if fine_len % coarse_len != 0:
            raise ValueError("fine_len must be divisible by coarse_len")
        self.fine_len = fine_len
        self.coarse_len = coarse_len
        self.dim = dim
        self.down = nn.Sequential(
            nn.Conv1d(in_ch, dim, kernel_size=9, stride=fine_len // coarse_len, padding=4),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.down(x.transpose(1, 2)).transpose(1, 2)
        if h.size(1) != self.coarse_len:
            h = F.interpolate(h.transpose(1, 2), size=self.coarse_len, mode="linear", align_corners=False).transpose(1, 2)
        return h, torch.zeros_like(h)


class FieldToWaveform(nn.Module):
    """Coarse field → (B, T, C) waveform."""

    def __init__(self, fine_len: int = 6000, coarse_len: int = 750, out_ch: int = 3, dim: int = 32):
        super().__init__()
        self.fine_len = fine_len
        self.up = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, out_ch, 5, padding=2),
        )

    def forward(self, h_real: torch.Tensor, h_imag: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = h_real if h_imag is None else h_real + 0.1 * h_imag
        y = F.interpolate(feat.transpose(1, 2), size=self.fine_len, mode="linear", align_corners=False)
        return self.up(y).transpose(1, 2).contiguous()


class HuygensDegradation(nn.Module):
    """Stack of Huygens blocks + weak residual Markov schedule."""

    def __init__(
        self,
        dim: int = 96,
        n_blocks: int = 1,
        timesteps: int = 4,
        sigma_min: float = 0.005,
        sigma_max: float = 0.08,
        gamma: float = 0.15,
        omega: float = 0.1,
        wave_speed: float = 6.25,
        local_window_sec: float = 15.0,
        principle: str = "huygens_fresnel",
        duration_sec: float = 60.0,
        coarse_len: int = 750,
        freeze_huygens: bool = True,
        h_mix_alpha: float = 0.25,
        forward_style: str = "markov",  # markov | sde
    ):
        super().__init__()
        if forward_style not in {"markov", "sde"}:
            raise ValueError("forward_style must be markov|sde")
        self.timesteps = int(timesteps)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.coarse_len = int(coarse_len)
        self.duration_sec = float(duration_sec)
        self.h_mix_alpha = float(h_mix_alpha)
        self.forward_style = str(forward_style)
        self.blocks = nn.ModuleList(
            [
                HuygensWaveBlock(
                    dim=dim,
                    gamma=gamma * (0.95 ** i),
                    omega=omega * (1.05 ** i),
                    wave_speed=wave_speed,
                    causal=True,
                    distance_mode="time",
                    local_window_sec=local_window_sec,
                    learnable_kernel_params=not freeze_huygens,
                    sparse_band=True,
                    principle=principle,
                )
                for i in range(n_blocks)
            ]
        )
        if freeze_huygens:
            for p in self.blocks.parameters():
                p.requires_grad = False
        t = torch.linspace(0.0, duration_sec, coarse_len).view(1, coarse_len, 1)
        self.register_buffer("t_grid", t, persistent=False)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        if t.dtype in (torch.int32, torch.int64, torch.long):
            u = t.float() / float(max(self.timesteps, 1))
        else:
            u = t.float().clamp(0, 1)
        return self.sigma_min + (self.sigma_max - self.sigma_min) * u

    def propagate_once(
        self,
        h_real: torch.Tensor,
        h_imag: torch.Tensor,
        rho: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = h_real.size(0)
        t = self.t_grid.expand(b, -1, -1)
        if rho is None:
            rho = torch.ones(b, h_real.size(1), 1, device=h_real.device, dtype=h_real.dtype)
        for blk in self.blocks:
            h_real, h_imag = blk(h_real, h_imag, t, rho)
        return h_real, h_imag

    def residual_step(
        self,
        h_real: torch.Tensor,
        h_imag: torch.Tensor,
        rho: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h ← (1-α) h + α H(h)."""
        a = self.h_mix_alpha
        if a <= 0.0:
            return h_real, h_imag
        h_p_r, h_p_i = self.propagate_once(h_real, h_imag, rho)
        return (1.0 - a) * h_real + a * h_p_r, (1.0 - a) * h_imag + a * h_p_i

    def forward_degrade(
        self,
        h0_real: torch.Tensor,
        h0_imag: torch.Tensor,
        t_steps: torch.Tensor,
        rho: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        apply_huygens: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Discrete physical degradation (markov residual or SDE EM)."""
        if self.forward_style == "sde":
            return self.forward_degrade_sde(
                h0_real, h0_imag, t_steps, rho=rho, generator=generator, apply_huygens=apply_huygens
            )
        h_r, h_i = h0_real, h0_imag
        max_t = int(t_steps.max().item())
        for k in range(1, max_t + 1):
            active = (t_steps >= k).float().view(-1, 1, 1)
            if apply_huygens and self.h_mix_alpha > 0:
                h_n_r, h_n_i = self.residual_step(h_r, h_i, rho)
                h_r = torch.where(active.bool().expand_as(h_r), h_n_r, h_r)
                h_i = torch.where(active.bool().expand_as(h_i), h_n_i, h_i)
            sig = self.sigma(torch.full((h_r.size(0),), k, device=h_r.device, dtype=torch.long)).view(-1, 1, 1)
            eps_r = torch.randn(h_r.shape, device=h_r.device, dtype=h_r.dtype, generator=generator)
            eps_i = torch.randn(h_i.shape, device=h_i.device, dtype=h_i.dtype, generator=generator)
            h_r = h_r + active * sig * eps_r
            h_i = h_i + active * sig * eps_i
        return h_r, h_i, self.sigma(t_steps).view(-1, 1, 1)

    def forward_degrade_sde(
        self,
        h0_real: torch.Tensor,
        h0_imag: torch.Tensor,
        t_steps: torch.Tensor,
        rho: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        apply_huygens: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Euler–Maruyama of dh = α(H(h)-h) dt + σ(t) dW.

        Time is normalized to [0,1] with Δt = 1/T. Noise uses √Δt scaling.
        """
        h_r, h_i = h0_real, h0_imag
        T = max(int(self.timesteps), 1)
        dt = 1.0 / float(T)
        sqrt_dt = dt ** 0.5
        max_t = int(t_steps.max().item())
        a = float(self.h_mix_alpha) if apply_huygens else 0.0
        for k in range(1, max_t + 1):
            active = (t_steps >= k).float().view(-1, 1, 1)
            if a > 0.0:
                h_p_r, h_p_i = self.propagate_once(h_r, h_i, rho)
                drift_r = a * (h_p_r - h_r)
                drift_i = a * (h_p_i - h_i)
            else:
                drift_r = torch.zeros_like(h_r)
                drift_i = torch.zeros_like(h_i)
            sig = self.sigma(torch.full((h_r.size(0),), k, device=h_r.device, dtype=torch.long)).view(-1, 1, 1)
            eps_r = torch.randn(h_r.shape, device=h_r.device, dtype=h_r.dtype, generator=generator)
            eps_i = torch.randn(h_i.shape, device=h_i.device, dtype=h_i.dtype, generator=generator)
            h_r = h_r + active * (drift_r * dt + sig * sqrt_dt * eps_r)
            h_i = h_i + active * (drift_i * dt + sig * sqrt_dt * eps_i)
        return h_r, h_i, self.sigma(t_steps).view(-1, 1, 1)


class ReverseDenoiser(nn.Module):
    """Predict clean waveform from degraded field + diffusion step."""

    def __init__(self, dim: int = 96, fine_len: int = 6000, hidden: int = 128, out_ch: int = 3):
        super().__init__()
        self.fine_len = fine_len
        self.t_emb = nn.Embedding(64, dim)
        self.mix = nn.Sequential(
            nn.Linear(dim * 2 + dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.read = FieldToWaveform(fine_len=fine_len, dim=dim, out_ch=out_ch)
        self.refine = nn.Sequential(
            nn.Conv1d(out_ch, hidden, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, out_ch, 7, padding=3),
        )

    def forward(self, h_r: torch.Tensor, h_i: torch.Tensor, t_steps: torch.Tensor) -> torch.Tensor:
        te = self.t_emb(t_steps.clamp(0, self.t_emb.num_embeddings - 1)).unsqueeze(1).expand(-1, h_r.size(1), -1)
        h = self.mix(torch.cat([h_r, h_i, te], dim=-1))
        x = self.read(h, h_i)
        return x + self.refine(x.transpose(1, 2)).transpose(1, 2)


def load_c2f_huygens_into(
    degrade: HuygensDegradation,
    c2f_ckpt: Union[str, Path],
    max_blocks: Optional[int] = None,
) -> dict:
    """Load frozen shared.* HuygensWaveBlock weights from c2f picker ckpt."""
    path = Path(c2f_ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict") or ck.get("model") or ck
    n = len(degrade.blocks) if max_blocks is None else min(len(degrade.blocks), max_blocks)
    loaded = []
    for i in range(n):
        prefix = f"shared.{i}."
        sub = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        if not sub:
            break
        missing, unexpected = degrade.blocks[i].load_state_dict(sub, strict=False)
        loaded.append({"block": i, "n_tensors": len(sub), "missing": missing, "unexpected": unexpected})
        for p in degrade.blocks[i].parameters():
            p.requires_grad = False
    return {"ckpt": str(path), "blocks_loaded": loaded}


class HuygensDegradationDiffusion(nn.Module):
    """Encode obs → optional weak residual-H → reverse → waveform."""

    def __init__(
        self,
        fine_len: int = 6000,
        coarse_len: int = 750,
        dim: int = 96,
        timesteps: int = 4,
        n_huygens_blocks: int = 1,
        freeze_huygens: bool = True,
        mode: str = "huygens",  # huygens | gaussian
        h_mix_alpha: float = 0.25,
        physics_prob: float = 0.5,
        forward_style: str = "markov",  # markov | sde
        **deg_kw,
    ):
        super().__init__()
        if mode not in {"huygens", "gaussian"}:
            raise ValueError("mode must be huygens|gaussian")
        self.mode = mode
        self.timesteps = timesteps
        self.physics_prob = float(physics_prob)
        self.forward_style = str(forward_style)
        self.encode = WaveformToField(fine_len, coarse_len, dim=dim)
        deg_args = {
            "sigma_min": 0.005,
            "sigma_max": 0.08,
            "gamma": 0.15,
            "omega": 0.1,
            "wave_speed": 6.25,
            "local_window_sec": 15.0,
            "principle": "huygens_fresnel",
            "duration_sec": 60.0,
        }
        deg_args.update({k: v for k, v in deg_kw.items() if k in deg_args or k in {"sigma_min", "sigma_max", "gamma", "omega", "wave_speed", "local_window_sec", "principle", "duration_sec"}})
        self.degrade = HuygensDegradation(
            dim=dim,
            n_blocks=n_huygens_blocks,
            timesteps=timesteps,
            coarse_len=coarse_len,
            freeze_huygens=freeze_huygens,
            h_mix_alpha=h_mix_alpha if mode == "huygens" else 0.0,
            forward_style=forward_style,
            **deg_args,
        )
        self.reverse = ReverseDenoiser(dim=dim, fine_len=fine_len, hidden=max(128, dim))
        self.decode0 = FieldToWaveform(fine_len=fine_len, coarse_len=coarse_len, dim=dim)

    def encode_field(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(x)

    def forward_degrade_waveform(
        self,
        x_obs: torch.Tensor,
        t_steps: torch.Tensor,
        apply_huygens: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h0_r, h0_i = self.encode(x_obs)
        use_h = False if self.mode == "gaussian" else (True if apply_huygens is None else bool(apply_huygens))
        if self.mode == "gaussian" or apply_huygens is False:
            # Match SDE noise scaling when forward_style=sde (no drift).
            T = max(int(self.timesteps), 1)
            dt = 1.0 / float(T)
            noise_scale = (dt ** 0.5) if self.forward_style == "sde" else 1.0
            u = t_steps.float() / float(T)
            sig = (self.degrade.sigma_min + (self.degrade.sigma_max - self.degrade.sigma_min) * u).view(-1, 1, 1)
            h_r = h0_r + noise_scale * sig * torch.randn_like(h0_r)
            h_i = h0_i + noise_scale * sig * torch.randn_like(h0_i)
            return h_r, h_i, h0_r, h0_i
        h_r, h_i, _ = self.degrade.forward_degrade(h0_r, h0_i, t_steps, apply_huygens=use_h)
        return h_r, h_i, h0_r, h0_i

    def forward(
        self,
        x0: torch.Tensor,
        t_steps: Optional[torch.Tensor] = None,
        x_obs: Optional[torch.Tensor] = None,
        apply_huygens: Optional[bool] = None,
    ) -> dict[str, torch.Tensor]:
        """x0 = event GT; x_obs = sensor-noisy observation."""
        b = x0.size(0)
        device = x0.device
        if t_steps is None:
            t_steps = torch.randint(1, self.timesteps + 1, (b,), device=device)
        x_in = x0 if x_obs is None else x_obs
        if apply_huygens is None:
            if self.mode != "huygens":
                apply_huygens = False
            elif self.training:
                # Stochastic weak physics; inference uses denoise_obs without H.
                apply_huygens = bool(torch.rand((), device=device).item() < self.physics_prob)
            else:
                apply_huygens = False
        h_r, h_i, _, _ = self.forward_degrade_waveform(x_in, t_steps, apply_huygens=apply_huygens)
        x_hat = self.reverse(h_r, h_i, t_steps)
        h0_r, h0_i = self.encode(x0)
        x_id = self.decode0(h0_r, h0_i)
        return {
            "x_hat": x_hat,
            "x_id": x_id,
            "t_steps": t_steps,
            "h_t_real": h_r,
            "h0_real": h0_r,
            "applied_huygens": torch.tensor(float(bool(apply_huygens)), device=device),
        }

    def denoise_obs(
        self, x_obs: torch.Tensor, t_steps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Inference: encode obs + light σ → reverse (no Huygens)."""
        b = x_obs.size(0)
        device = x_obs.device
        if t_steps is None:
            t_steps = torch.full((b,), max(1, self.timesteps // 2), device=device, dtype=torch.long)
        h_r, h_i = self.encode(x_obs)
        T = max(int(self.timesteps), 1)
        u = t_steps.float() / float(T)
        sig = (self.degrade.sigma_min + (self.degrade.sigma_max - self.degrade.sigma_min) * u).view(-1, 1, 1)
        noise_scale = (1.0 / float(T)) ** 0.5 if self.forward_style == "sde" else 1.0
        h_r = h_r + 0.25 * noise_scale * sig * torch.randn_like(h_r)
        h_i = h_i + 0.25 * noise_scale * sig * torch.randn_like(h_i)
        return self.reverse(h_r, h_i, t_steps)

    def reconstruction_loss(
        self,
        x0: torch.Tensor,
        out: dict[str, torch.Tensor],
        id_weight: float = 0.5,
    ) -> torch.Tensor:
        rec = F.mse_loss(out["x_hat"], x0)
        env0 = x0.abs().mean(-1)
        envh = out["x_hat"].abs().mean(-1)
        env = F.l1_loss(envh, env0)
        ident = F.mse_loss(out["x_id"], x0)
        return rec + 0.25 * env + id_weight * ident
