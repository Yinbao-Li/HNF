#!/usr/bin/env python
"""Probe interpretability of WaveGRU T=120 on RadHAR test set.

Extracts named wave quantities (rho, energy envelope) and asks:
  1. Do they separate the 5 activities?
  2. How much accuracy is linearly readable from these scalars vs the GRU head?

  python studies/cross_domain/probe_radhar_wave_explain.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from hnf.radhar_cls_dataset import ACTIVITY_TO_IDX, RadHARClsDataset
from hnf.radhar_huygens_cls import WaveGRUModel, build_time_axis
from hnf.radhar_io import ACTIVITIES

N_CLASSES = len(ACTIVITIES)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/radhar/Data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/mmwave/radhar_cls_cache"))
    p.add_argument("--ckpt", type=Path,
                   default=Path("outputs/mmwave/radhar_huygens_cls_v4_wavegru_t120/best.pt"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/mmwave/radhar_wave_explain_v1"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


@torch.no_grad()
def forward_fields(model: WaveGRUModel, x: torch.Tensor, t: torch.Tensor) -> dict:
    b, _, seq_len = x.shape
    if t is None:
        t = build_time_axis(seq_len, model.epoch_sec, device=x.device)
        t = t.unsqueeze(0).expand(b, seq_len, 1)
    xs = model.stem(x)
    xt = xs.transpose(1, 2)
    rho = model.medium_net(xt)
    h_real = model.source_embed(xt)
    h_imag = torch.zeros_like(h_real)
    for layer in model.wave_layers:
        h_real, h_imag = layer(h_real, h_imag, t=t, rho=rho)
    energy_t = h_real ** 2 + h_imag ** 2
    env = energy_t.mean(dim=-1)  # (B, T)
    out_gru, _ = model.gru(energy_t)
    logits = model.head(out_gru[:, -1, :])
    return {"logits": logits, "rho": rho, "env": env, "energy_t": energy_t}


def envelope_period_frames(env: np.ndarray, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Dominant FFT bin of demeaned envelope → period (frames) and freq (Hz)."""
    x = env - env.mean(axis=1, keepdims=True)
    mag = np.abs(np.fft.rfft(x, axis=1))
    mag[:, 0] = 0.0
    peak = mag[:, 1:].argmax(axis=1) + 1
    n = env.shape[1]
    freq_hz = peak * fps / n
    period = np.where(peak > 0, n / peak, np.nan)
    return period, freq_hz


def class_sep_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d between two 1-d groups."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    s = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if s < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / s)


def fit_linear_probe(X: np.ndarray, y: np.ndarray) -> dict:
    """Multinomial logistic via one-vs-rest least squares + argmax (no sklearn)."""
    n, d = X.shape
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xb = np.concatenate([Xn, np.ones((n, 1))], axis=1)
    W = []
    for k in range(N_CLASSES):
        yk = (y == k).astype(np.float64)
        w, *_ = np.linalg.lstsq(Xb, yk, rcond=None)
        W.append(w)
    W = np.stack(W, axis=1)  # (d+1, K)
    scores = Xb @ W
    pred = scores.argmax(axis=1)
    acc = float((pred == y).mean())
    per = {}
    for name, idx in ACTIVITY_TO_IDX.items():
        m = y == idx
        per[name] = float((pred[m] == idx).mean()) if m.any() else float("nan")
    return {"accuracy": acc, "per_class_recall": per}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    t_steps = int(ckpt_args.get("t_steps", 120))
    n_ch = int(ckpt.get("n_channels", 312))

    ds = RadHARClsDataset(
        args.data_dir, "test", augment=False,
        n_range_bins=24, t_steps=t_steps, stride_frames=10,
        feature_mode="rich", include_range_doppler=True, n_doppler_bins=8,
        cache_dir=args.cache_dir,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")

    epoch_sec = ds.epoch_sec
    model = WaveGRUModel(
        n_channels=n_ch, n_classes=N_CLASSES,
        stem_ch=int(ckpt_args.get("stem_ch", 64)),
        embed_dim=int(ckpt_args.get("embed_dim", 128)),
        num_wave_layers=int(ckpt_args.get("num_layers", 4)),
        gru_hidden=int(ckpt_args.get("gru_hidden", 128)),
        gru_layers=int(ckpt_args.get("gru_layers", 2)),
        epoch_sec=epoch_sec,
        local_window_sec=min(0.5, epoch_sec * 0.4),
        dropout=0.0,
        learnable_kernel_params=False,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ys, preds = [], []
    rho_mean, rho_std, e_mean, e_max, e_std, e_peak_t = [], [], [], [], [], []
    envs = []

    for batch in loader:
        x = batch["x"].to(device)
        t = batch["t"].to(device)
        y = batch["y"].numpy()
        out = forward_fields(model, x, t)
        env = out["env"].cpu().numpy()
        rho = out["rho"].cpu().numpy()
        logits = out["logits"].cpu().numpy()
        pred = logits.argmax(-1)
        ys.append(y)
        preds.append(pred)
        rho_s = rho.reshape(rho.shape[0], -1)
        rho_mean.append(rho_s.mean(axis=1))
        rho_std.append(rho_s.std(axis=1))
        e_mean.append(env.mean(axis=1))
        e_max.append(env.max(axis=1))
        e_std.append(env.std(axis=1))
        e_peak_t.append(env.argmax(axis=1) / max(env.shape[1] - 1, 1))
        envs.append(env)

    y = np.concatenate(ys)
    pred = np.concatenate(preds)
    rho_mean = np.concatenate(rho_mean)
    rho_std = np.concatenate(rho_std)
    e_mean = np.concatenate(e_mean)
    e_max = np.concatenate(e_max)
    e_std = np.concatenate(e_std)
    e_peak_t = np.concatenate(e_peak_t)
    env = np.concatenate(envs, axis=0)
    period, freq_hz = envelope_period_frames(env, fps=ds.fps)

    model_acc = float((pred == y).mean())

    per_class = {}
    class_env = {}
    for name, idx in ACTIVITY_TO_IDX.items():
        m = y == idx
        per_class[name] = {
            "n": int(m.sum()),
            "model_recall": float((pred[m] == idx).mean()) if m.any() else float("nan"),
            "rho_mean": float(rho_mean[m].mean()),
            "rho_std": float(rho_std[m].mean()),
            "energy_mean": float(e_mean[m].mean()),
            "energy_std": float(e_std[m].mean()),
            "energy_peak_frac": float(e_peak_t[m].mean()),
            "period_frames": float(np.nanmean(period[m])),
            "dom_freq_hz": float(np.nanmean(freq_hz[m])),
        }
        class_env[name] = env[m].mean(axis=0).tolist()

    # pairwise Cohen's d on rho_mean and dom_freq
    names = list(ACTIVITIES)
    d_rho, d_freq = {}, {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ma, mb = y == ACTIVITY_TO_IDX[a], y == ACTIVITY_TO_IDX[b]
            d_rho[f"{a}-vs-{b}"] = class_sep_d(rho_mean[ma], rho_mean[mb])
            d_freq[f"{a}-vs-{b}"] = class_sep_d(freq_hz[ma], freq_hz[mb])

    feats = np.stack([rho_mean, rho_std, e_mean, e_max, e_std, e_peak_t, period, freq_hz], axis=1)
    feats = np.nan_to_num(feats, nan=0.0)
    probe = fit_linear_probe(feats, y)

    # energy envelope linear probe (full T) — how much is in the 1-d envelope
    probe_env = fit_linear_probe(env, y)

    # FFT of envelope (periodicity signature)
    env_fft = np.abs(np.fft.rfft(env - env.mean(1, keepdims=True), axis=1))[:, 1:17]
    probe_fft = fit_linear_probe(env_fft, y)

    summary = {
        "model_accuracy": model_acc,
        "n_test": int(len(y)),
        "t_steps": t_steps,
        "linear_probe_named_scalars": probe,
        "linear_probe_energy_envelope": probe_env,
        "linear_probe_envelope_fft16": probe_fft,
        "per_class": per_class,
        "cohens_d_rho_mean": d_rho,
        "cohens_d_dom_freq": d_freq,
        "feature_names": [
            "rho_mean", "rho_std", "energy_mean", "energy_max",
            "energy_std", "energy_peak_frac", "period_frames", "dom_freq_hz",
        ],
        "class_mean_envelope": class_env,
    }
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# RadHAR WaveGRU interpretability probe",
        "",
        f"Checkpoint: `{args.ckpt}` | test n={len(y)} T={t_steps}",
        f"Full WaveGRU accuracy: **{model_acc:.4f}**",
        "",
        "## Linear probes on named quantities",
        "",
        f"- 8 scalars (ρ, energy stats, period): **{probe['accuracy']:.4f}**",
        f"- energy envelope E(t) raw: **{probe_env['accuracy']:.4f}**",
        f"- envelope FFT (16 bins): **{probe_fft['accuracy']:.4f}**",
        "",
        "## Per-class named stats",
        "",
        "| class | n | ρ mean | E mean | period (fr) | f_dom (Hz) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ACTIVITIES:
        c = per_class[name]
        lines.append(
            f"| {name} | {c['n']} | {c['rho_mean']:.4f} | {c['energy_mean']:.4f} "
            f"| {c['period_frames']:.1f} | {c['dom_freq_hz']:.3f} |"
        )
    lines += [
        "",
        "## Cohen's d (jack vs jump is the hard pair)",
        "",
        f"- ρ: jack-vs-jump = {d_rho.get('jack-vs-jump', float('nan')):.3f}",
        f"- f_dom: jack-vs-jump = {d_freq.get('jack-vs-jump', float('nan')):.3f}",
        "",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"\n[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
