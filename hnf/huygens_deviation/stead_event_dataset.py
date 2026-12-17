# -*- coding: utf-8 -*-
"""STEAD multi-station event loader for Huygens deviation experiments.

Each sample is one earthquake (source_id) with ≥ min_stations receivers.
Waveforms are aligned to source origin time on a common relative grid and
reduced to a non-negative envelope state X ∈ R^{N×T} (Phase-1 mechanism field).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from hnf.huygens_deviation.geometry import haversine_km, latlon_to_local_km, pairwise_distance_km
from hnf.stead_picking_dataset import STEAD_DIR, TEST_SPLIT


@dataclass
class EventTraceRef:
    trace_name: str
    chunk: int
    receiver_code: str
    lat: float
    lon: float
    elev_m: float
    p_sample: Optional[int]
    s_sample: Optional[int]
    source_distance_km: float
    snr_db: float
    trace_start_time: str
    source_origin_time: str


@dataclass
class EventRef:
    source_id: str
    traces: list[EventTraceRef]
    source_lat: float
    source_lon: float
    source_depth_km: float
    source_magnitude: float
    split: str


def _parse_utc(ts: str) -> np.datetime64:
    # STEAD uses strings like "2006-07-23 15:58:59.000000"
    s = str(ts).strip().replace("T", " ")
    if "." in s:
        s = s.split(".")[0] + "." + s.split(".")[1][:6]
    return np.datetime64(s)


def _as_float(v, default: float = float("nan")) -> float:
    """Parse STEAD scalars that may be strings / array-like dumps."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    try:
        if pd.isna(v):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(v, (int, float, np.floating, np.integer)):
        return float(v)
    s = str(v).strip()
    if not s:
        return default
    if s.startswith("["):
        # e.g. "[68.4 67.2 63.1]" → mean of components
        inner = s.strip("[]")
        parts = [p for p in inner.replace(",", " ").split() if p]
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except ValueError:
                continue
        return float(np.mean(vals)) if vals else default
    try:
        return float(s)
    except ValueError:
        return default


def _envelope_3c(wave_tc: np.ndarray) -> np.ndarray:
    """Non-negative scalar envelope from (T, 3) waveform."""
    rms = np.sqrt(np.mean(np.square(wave_tc.astype(np.float32)), axis=-1) + 1e-12)
    return rms


class STEADMultiStationEventDataset(Dataset):
    """Event-level STEAD dataset for graph propagation / α inversion."""

    def __init__(
        self,
        split: str,
        min_stations: int = 5,
        max_stations: int = 12,
        seq_len: int = 120,
        duration_sec: float = 60.0,
        t_start_sec: float = 0.0,
        max_events: Optional[int] = None,
        seed: int = 42,
        stead_dir: Path | str | None = None,
        chunks: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
        require_p: bool = True,
        channel_mode: str = "envelope",
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if channel_mode not in {"envelope", "z"}:
            raise ValueError(f"Unknown channel_mode: {channel_mode}")

        self.split = split
        self.min_stations = int(min_stations)
        self.max_stations = int(max_stations)
        self.seq_len = int(seq_len)
        self.duration_sec = float(duration_sec)
        self.t_start_sec = float(t_start_sec)
        self.seed = int(seed)
        self.sample_rate = 100.0
        self.channel_mode = channel_mode
        self.stead_dir = Path(stead_dir) if stead_dir is not None else STEAD_DIR
        self.require_p = bool(require_p)
        self.max_events = max_events
        self._handles: dict[int, h5py.File] = {}
        self._paths = {
            i: self.stead_dir / f"chunk{i}_eofextract" / f"chunk{i}.hdf5" for i in chunks
        }

        cache_key = (
            f"hdev_events_split-{split}_min{self.min_stations}_maxN{self.max_stations}"
            f"_chunks{'-'.join(map(str, chunks))}_reqP{int(require_p)}.npz"
        )
        cache_path = self.stead_dir / ".cache" / cache_key
        events = self._load_or_build_events(cache_path, chunks=chunks)
        rng = np.random.default_rng(self.seed)
        if split != "test":
            rng.shuffle(events)
        if max_events is not None:
            events = events[: int(max_events)]
        self.events = events

    def _load_or_build_events(
        self, cache_path: Path, chunks: tuple[int, ...]
    ) -> list[EventRef]:
        if cache_path.exists():
            try:
                payload = np.load(cache_path, allow_pickle=True)
                events = list(payload["events"])
                if events and isinstance(events[0], EventRef):
                    return events
            except Exception:
                pass
        events = self._build_events(chunks=chunks, require_p=self.require_p)
        # Only persist full catalogs (smoke/early-stop builds are incomplete).
        if self.max_events is None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, events=np.array(events, dtype=object))
        return events

    def _build_events(self, chunks: tuple[int, ...], require_p: bool) -> list[EventRef]:
        frames: list[pd.DataFrame] = []
        cols = [
            "trace_name",
            "trace_category",
            "network_code",
            "receiver_code",
            "receiver_latitude",
            "receiver_longitude",
            "receiver_elevation_m",
            "p_arrival_sample",
            "s_arrival_sample",
            "source_id",
            "source_latitude",
            "source_longitude",
            "source_depth_km",
            "source_magnitude",
            "source_distance_km",
            "source_origin_time",
            "trace_start_time",
            "snr_db",
        ]
        for c in chunks:
            csv_path = self.stead_dir / f"chunk{c}_eofextract" / f"chunk{c}.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
            df = df[df["trace_category"] != "noise"].copy()
            df["chunk"] = c
            frames.append(df)
            print(f"[STEAD-HDev] loaded chunk{c}: {len(df)} event traces", flush=True)
        if not frames:
            raise FileNotFoundError(f"No STEAD chunk CSVs under {self.stead_dir}")

        all_df = pd.concat(frames, ignore_index=True)
        all_df = all_df.sort_values(["source_id", "chunk"]).drop_duplicates(
            subset=["source_id", "trace_name"], keep="first"
        )
        # Vectorized prefilter: only multi-station sources.
        sizes = all_df.groupby("source_id").size()
        keep_ids = sizes[sizes >= self.min_stations].index
        all_df = all_df[all_df["source_id"].isin(keep_ids)].copy()
        print(
            f"[STEAD-HDev] multi-station sources (≥{self.min_stations}): {len(keep_ids)}",
            flush=True,
        )

        # Cheap SNR proxy for ranking (string arrays → 0).
        def _snr_quick(v) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return _as_float(v, 0.0)

        all_df["_snr"] = all_df["snr_db"].map(_snr_quick)
        all_df = all_df.sort_values(["source_id", "_snr"], ascending=[True, False])
        all_df = all_df.drop_duplicates(
            subset=["source_id", "network_code", "receiver_code"], keep="first"
        )
        # Re-filter after receiver dedup.
        sizes = all_df.groupby("source_id").size()
        keep_ids = sizes[sizes >= self.min_stations].index
        all_df = all_df[all_df["source_id"].isin(keep_ids)]

        test_names = TEST_SPLIT
        events: list[EventRef] = []
        # Early stop when only a small smoke subset is requested.
        target = None if self.max_events is None else int(self.max_events) * 3

        for source_id, sub in all_df.groupby("source_id", sort=False):
            sub = sub.head(self.max_stations)
            if len(sub) < self.min_stations:
                continue

            n_test = int(sub["trace_name"].isin(test_names).sum())
            if n_test == len(sub):
                ev_split = "test"
            elif n_test == 0:
                digest = hashlib.md5(str(source_id).encode("utf-8")).hexdigest()
                h = int(digest[:8], 16) % 100
                ev_split = "val" if h < 5 else "train"
            else:
                ev_split = "test" if n_test >= (len(sub) / 2) else "val"

            if ev_split != self.split:
                continue

            traces: list[EventTraceRef] = []
            ok = True
            for row in sub.itertuples(index=False):
                p_sample = None if pd.isna(row.p_arrival_sample) else int(row.p_arrival_sample)
                s_sample = None if pd.isna(row.s_arrival_sample) else int(row.s_arrival_sample)
                if require_p and p_sample is None:
                    ok = False
                    break
                traces.append(
                    EventTraceRef(
                        trace_name=str(row.trace_name),
                        chunk=int(row.chunk),
                        receiver_code=f"{row.network_code}.{row.receiver_code}",
                        lat=float(row.receiver_latitude),
                        lon=float(row.receiver_longitude),
                        elev_m=_as_float(getattr(row, "receiver_elevation_m", np.nan), 0.0),
                        p_sample=p_sample,
                        s_sample=s_sample,
                        source_distance_km=_as_float(row.source_distance_km),
                        snr_db=float(getattr(row, "_snr", 0.0)),
                        trace_start_time=str(row.trace_start_time),
                        source_origin_time=str(row.source_origin_time),
                    )
                )
            if not ok or len(traces) < self.min_stations:
                continue

            events.append(
                EventRef(
                    source_id=str(source_id),
                    traces=traces,
                    source_lat=float(sub["source_latitude"].iloc[0]),
                    source_lon=float(sub["source_longitude"].iloc[0]),
                    source_depth_km=_as_float(sub["source_depth_km"].iloc[0]),
                    source_magnitude=_as_float(sub["source_magnitude"].iloc[0]),
                    split=ev_split,
                )
            )
            if target is not None and len(events) >= target:
                break

        print(f"[STEAD-HDev] split={self.split} events built: {len(events)}", flush=True)
        return events

    def __len__(self) -> int:
        return len(self.events)

    def _get_handle(self, chunk: int) -> h5py.File:
        h = self._handles.get(chunk)
        if h is None:
            h = h5py.File(self._paths[chunk], "r")
            self._handles[chunk] = h
        return h

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | list[str]]:
        ev = self.events[idx]
        n = len(ev.traces)
        dt = self.duration_sec / float(self.seq_len)
        grid = self.t_start_sec + np.arange(self.seq_len, dtype=np.float64) * dt

        states = np.zeros((n, self.seq_len), dtype=np.float32)
        p_rel = np.full(n, np.nan, dtype=np.float32)
        s_rel = np.full(n, np.nan, dtype=np.float32)
        dist_src = np.full(n, np.nan, dtype=np.float32)
        lats = np.zeros(n, dtype=np.float32)
        lons = np.zeros(n, dtype=np.float32)
        names: list[str] = []

        for i, tr in enumerate(ev.traces):
            names.append(tr.receiver_code)
            lats[i] = tr.lat
            lons[i] = tr.lon
            dist_src[i] = tr.source_distance_km
            wave = np.asarray(self._get_handle(tr.chunk)["data"][tr.trace_name][()], dtype=np.float32)
            # (6000, 3)
            if self.channel_mode == "z":
                # STEAD order is typically E, N, Z — use last channel as vertical proxy.
                env = np.abs(wave[:, -1])
            else:
                env = _envelope_3c(wave)

            t0 = _parse_utc(tr.trace_start_time)
            origin = _parse_utc(tr.source_origin_time)
            start_rel = (t0 - origin) / np.timedelta64(1, "s")
            raw_t = start_rel + np.arange(env.shape[0], dtype=np.float64) / self.sample_rate
            # Interpolate envelope onto common origin-relative grid.
            states[i] = np.interp(grid, raw_t, env, left=0.0, right=0.0).astype(np.float32)

            if tr.p_sample is not None:
                p_rel[i] = float(start_rel + tr.p_sample / self.sample_rate)
            if tr.s_sample is not None:
                s_rel[i] = float(start_rel + tr.s_sample / self.sample_rate)

        # Per-event normalization (keeps relative station amplitudes).
        scale = float(np.sqrt(np.mean(states**2) + 1e-8))
        states = states / scale

        xy = latlon_to_local_km(lats, lons, lat0=ev.source_lat, lon0=ev.source_lon)
        dist_ij = pairwise_distance_km(xy)
        # Source–station epicentral distance from catalog when available, else haversine.
        for i, tr in enumerate(ev.traces):
            if not np.isfinite(dist_src[i]):
                dist_src[i] = float(
                    haversine_km(ev.source_lat, ev.source_lon, float(tr.lat), float(tr.lon))
                )

        return {
            "x": torch.from_numpy(states),  # (N, T)
            "t": torch.from_numpy(grid.astype(np.float32)),  # (T,)
            "xy_km": torch.from_numpy(xy),  # (N, 2)
            "dist_ij_km": torch.from_numpy(dist_ij),  # (N, N)
            "dist_src_km": torch.from_numpy(dist_src),  # (N,)
            "p_rel_sec": torch.from_numpy(p_rel),
            "s_rel_sec": torch.from_numpy(s_rel),
            "source_depth_km": torch.tensor(ev.source_depth_km, dtype=torch.float32),
            "source_magnitude": torch.tensor(ev.source_magnitude, dtype=torch.float32),
            "n_stations": torch.tensor(n, dtype=torch.long),
            "dt_sec": torch.tensor(dt, dtype=torch.float32),
            "source_id": ev.source_id,
            "station_names": names,
            "scale": torch.tensor(scale, dtype=torch.float32),
        }


def collate_pad_events(
    batch: list[dict],
) -> dict[str, torch.Tensor | list]:
    """Pad variable-N events to a batch with station mask."""
    b = len(batch)
    n_max = max(int(s["n_stations"]) for s in batch)
    t = int(batch[0]["x"].shape[-1])
    x = torch.zeros(b, n_max, t, dtype=torch.float32)
    xy = torch.zeros(b, n_max, 2, dtype=torch.float32)
    dist_ij = torch.zeros(b, n_max, n_max, dtype=torch.float32)
    dist_src = torch.zeros(b, n_max, dtype=torch.float32)
    p_rel = torch.full((b, n_max), float("nan"), dtype=torch.float32)
    s_rel = torch.full((b, n_max), float("nan"), dtype=torch.float32)
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    t_grid = batch[0]["t"]
    dt = torch.stack([s["dt_sec"] for s in batch])
    depth = torch.stack([s["source_depth_km"] for s in batch])
    mag = torch.stack([s["source_magnitude"] for s in batch])
    source_ids = [s["source_id"] for s in batch]
    station_names = [s["station_names"] for s in batch]

    for i, s in enumerate(batch):
        n = int(s["n_stations"])
        x[i, :n] = s["x"]
        xy[i, :n] = s["xy_km"]
        dist_ij[i, :n, :n] = s["dist_ij_km"]
        dist_src[i, :n] = s["dist_src_km"]
        p_rel[i, :n] = s["p_rel_sec"]
        s_rel[i, :n] = s["s_rel_sec"]
        mask[i, :n] = True

    return {
        "x": x,
        "t": t_grid,
        "xy_km": xy,
        "dist_ij_km": dist_ij,
        "dist_src_km": dist_src,
        "p_rel_sec": p_rel,
        "s_rel_sec": s_rel,
        "station_mask": mask,
        "dt_sec": dt,
        "source_depth_km": depth,
        "source_magnitude": mag,
        "source_id": source_ids,
        "station_names": station_names,
    }
