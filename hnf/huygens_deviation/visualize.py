# -*- coding: utf-8 -*-
"""Visualization helpers for α and rollouts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def save_alpha_heatmap(
    path: Path | str,
    alpha: torch.Tensor | np.ndarray,
    dist_ij_km: torch.Tensor | np.ndarray,
    station_names: list[str],
    source_id: str,
    t_index: int | None = None,
) -> None:
    """Heatmap of α_ij (mean over time or single frame)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(alpha, torch.Tensor):
        a = alpha.detach().cpu().numpy()
    else:
        a = np.asarray(alpha)
    if a.ndim == 3:
        mat = a.mean(axis=-1) if t_index is None else a[:, :, int(t_index)]
    else:
        mat = a
    if isinstance(dist_ij_km, torch.Tensor):
        d = dist_ij_km.detach().cpu().numpy()
    else:
        d = np.asarray(dist_ij_km)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(mat, cmap="magma", aspect="equal")
    axes[0].set_title(f"α edges — {source_id}")
    axes[0].set_xticks(range(len(station_names)))
    axes[0].set_yticks(range(len(station_names)))
    axes[0].set_xticklabels(station_names, rotation=90, fontsize=7)
    axes[0].set_yticklabels(station_names, fontsize=7)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(d, cmap="viridis", aspect="equal")
    axes[1].set_title("distance (km)")
    axes[1].set_xticks(range(len(station_names)))
    axes[1].set_yticks(range(len(station_names)))
    axes[1].set_xticklabels(station_names, rotation=90, fontsize=7)
    axes[1].set_yticklabels(station_names, fontsize=7)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_rollout_panel(
    path: Path | str,
    x_true: torch.Tensor | np.ndarray,
    x_pred: torch.Tensor | np.ndarray,
    station_names: list[str],
    source_id: str,
    max_stations: int = 6,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(x_true, torch.Tensor):
        xt = x_true.detach().cpu().numpy()
    else:
        xt = np.asarray(x_true)
    if isinstance(x_pred, torch.Tensor):
        xp = x_pred.detach().cpu().numpy()
    else:
        xp = np.asarray(x_pred)
    n = min(xt.shape[0], max_stations)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.6 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for i in range(n):
        axes[i].plot(xt[i], color="0.3", lw=1.0, label="true")
        pad = np.concatenate([xp[i], [xp[i, -1]]]) if xp.shape[-1] == xt.shape[-1] - 1 else xp[i]
        axes[i].plot(pad[: xt.shape[-1]], color="C1", lw=1.0, alpha=0.85, label="pred")
        axes[i].set_ylabel(station_names[i], fontsize=8)
        if i == 0:
            axes[i].legend(loc="upper right", fontsize=7)
            axes[i].set_title(source_id)
    axes[-1].set_xlabel("time bin")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_alpha_npz(
    path: Path | str,
    alpha: torch.Tensor | np.ndarray,
    source_id: str,
    meta: dict | None = None,
) -> Path:
    """Persist per-sample α(x,t) for later physics interpretation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(alpha, torch.Tensor):
        a = alpha.detach().cpu().numpy()
    else:
        a = np.asarray(alpha)
    payload = {"alpha": a, "source_id": source_id}
    if meta:
        payload.update(meta)
    np.savez_compressed(path, **payload)
    return path
