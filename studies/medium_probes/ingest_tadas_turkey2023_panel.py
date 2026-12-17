#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ingest AFAD TADAS / TDVMS zip dumps into a Türkiye panel HDF5.

Drop event zips (SAC or miniSEED, 3C acceleration or velocity) into
``raw_zips/``, provide a station coordinate CSV (or inventory), and this
script builds ``panel_downloaded.csv`` + ``waveforms.hdf5`` compatible with
``label_turkey2023_shape.py``.

Acceleration is integrated to velocity (detrend → integrate → detrend →
taper) before resampling to 100 Hz / 60 s windows, so the frozen PNF
checkpoint sees STEAD-like units in shape (z-scored per trace at label time).

Example
-------
  PYTHONPATH=. python studies/medium_probes/ingest_tadas_turkey2023_panel.py \\
    --raw-dir data/turkey2023_tadas/raw_zips \\
    --events data/turkey2023_ko/events_emsc.csv \\
    --stations data/turkey2023_tadas/stations_tk.csv \\
    --output-dir data/turkey2023_tadas
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import read, UTCDateTime, Stream
from obspy.geodetics import gps2dist_azimuth


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest TADAS/TDVMS zips to HNF Turkey panel")
    p.add_argument("--raw-dir", default="data/turkey2023_tadas/raw_zips")
    p.add_argument("--events", default="data/turkey2023_ko/events_emsc.csv")
    p.add_argument("--stations", default="data/turkey2023_tadas/stations_tk.csv")
    p.add_argument("--output-dir", default="data/turkey2023_tadas")
    p.add_argument("--dist-min", type=float, default=20.0)
    p.add_argument("--dist-max", type=float, default=120.0)
    p.add_argument("--window-sec", type=float, default=60.0)
    p.add_argument("--target-sr", type=float, default=100.0)
    p.add_argument("--pre-p-sec", type=float, default=5.0)
    p.add_argument("--vp", type=float, default=6.0)
    p.add_argument("--min-station-traces", type=int, default=20)
    return p.parse_args()


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0] / 1000.0


def _to_velocity(st: Stream) -> Stream:
    out = st.copy()
    for tr in out:
        unit = (tr.stats.get("unit") or getattr(tr.stats, "unit", "") or "").lower()
        ch = tr.stats.channel.upper()
        is_acc = ("m/s**2" in unit) or ("m/s^2" in unit) or ch.startswith(("HN", "HG", "BN", "EN"))
        tr.detrend("demean")
        tr.taper(max_percentage=0.01, type="cosine")
        if is_acc:
            tr.integrate()
            tr.detrend("demean")
        # else assume already velocity / displacement-like; still demean
    return out


def _stream_to_3c(st: Stream, target_sr: float, n_samples: int) -> np.ndarray | None:
    if len(st) == 0:
        return None
    st = _to_velocity(st)
    st.merge(method=1, fill_value=0)
    comps = {}
    for tr in st:
        ch = tr.stats.channel[-1].upper()
        if ch in ("Z", "N", "E", "1", "2"):
            comps[ch] = tr
    if "Z" not in comps:
        return None
    if "N" not in comps and "1" in comps:
        comps["N"] = comps["1"]
    if "E" not in comps and "2" in comps:
        comps["E"] = comps["2"]
    if "N" not in comps or "E" not in comps:
        return None
    arrs = []
    for key in ("E", "N", "Z"):
        tr = comps[key].copy()
        if abs(float(tr.stats.sampling_rate) - target_sr) > 0.1:
            tr.resample(target_sr)
        data = np.asarray(tr.data, dtype=np.float64)
        if data.size < n_samples:
            data = np.concatenate([data, np.zeros(n_samples - data.size)])
        arrs.append(data[:n_samples])
    return np.stack(arrs, axis=-1).astype(np.float32)


def _parse_station_from_name(name: str) -> tuple[str, str]:
    # TK.3117... or 3117 or KO_KMRS
    m = re.search(r"(TK|KO|TU|TB)[._-]?([A-Za-z0-9]+)", name.upper())
    if m:
        return m.group(1), m.group(2)
    m = re.search(r"([0-9]{4})", name)
    if m:
        return "TK", m.group(1)
    return "", ""


def main() -> None:
    args = parse_args()
    raw = Path(args.raw_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.events)
    stations = pd.read_csv(args.stations)
    if "site" not in stations.columns:
        stations["site"] = stations["network"].astype(str) + "." + stations["station"].astype(str)
    sta_map = stations.set_index("site")

    n_samples = int(round(args.window_sec * args.target_sr))
    h5_path = out / "waveforms.hdf5"
    rows = []
    zips = sorted(raw.glob("**/*"))
    zips = [p for p in zips if p.suffix.lower() in {".zip", ".sac", ".mseed", ".ms", ".miniseed"} or p.is_dir()]
    if not zips:
        raise SystemExit(
            f"No raw files under {raw}. Download TADAS event packs (SAC/mseed) into this folder "
            f"(see docs/medium_probes/TURKEY2023_HARDENING_PROTOCOL.md)."
        )

    # Match events by nearest origin time when zip mtime/name contains timestamp
    events["t"] = pd.to_datetime(events["origin_time"], utc=True, errors="coerce")

    with h5py.File(h5_path, "a") as h5:
        grp = h5.require_group("data")
        for path in zips:
            streams: list[Stream] = []
            try:
                if path.suffix.lower() == ".zip":
                    with zipfile.ZipFile(path, "r") as zf:
                        for info in zf.namelist():
                            if info.lower().endswith((".sac", ".sac.d", ".mseed", ".ms", ".miniseed")):
                                with zf.open(info) as f:
                                    streams.append(read(f))
                elif path.is_file():
                    streams.append(read(str(path)))
            except Exception as exc:
                print(f"[skip] {path.name}: {exc}", flush=True)
                continue
            if not streams:
                continue
            st_all = Stream()
            for s in streams:
                st_all += s
            # group by station
            by_sta: dict[str, Stream] = {}
            for tr in st_all:
                net = (tr.stats.network or "").upper() or "TK"
                sta = (tr.stats.station or "").upper()
                if not sta:
                    n2, s2 = _parse_station_from_name(tr.stats.channel + tr.stats.station)
                    net, sta = n2 or net, s2 or sta
                key = f"{net}.{sta}"
                by_sta.setdefault(key, Stream()).append(tr)

            # pick nearest event by trace start
            t0 = min(tr.stats.starttime for tr in st_all)
            ev = events.iloc[(events["t"] - pd.Timestamp(t0.datetime, tz="UTC")).abs().argmin()]

            for site, st in by_sta.items():
                if site not in sta_map.index:
                    # try station code only
                    code = site.split(".")[-1]
                    hits = stations[stations["station"].astype(str).str.upper() == code]
                    if hits.empty:
                        continue
                    rec_sta = hits.iloc[0]
                    site = str(rec_sta["site"])
                else:
                    rec_sta = sta_map.loc[site]
                    if isinstance(rec_sta, pd.DataFrame):
                        rec_sta = rec_sta.iloc[0]
                dist = _haversine_km(ev.src_lat, ev.src_lon, float(rec_sta.rcv_lat), float(rec_sta.rcv_lon))
                if not (args.dist_min <= dist <= args.dist_max):
                    continue
                origin = UTCDateTime(pd.Timestamp(ev.origin_time).to_pydatetime())
                p_arr = origin + dist / args.vp
                start = p_arr - args.pre_p_sec
                end = start + args.window_sec
                st_w = st.copy().trim(starttime=start, endtime=end, pad=True, fill_value=0)
                x = _stream_to_3c(st_w, args.target_sr, n_samples)
                if x is None:
                    continue
                trace_name = (
                    f"{site}_{pd.Timestamp(ev.origin_time).strftime('%Y%m%d%H%M%S')}_"
                    f"{int(round(dist * 10)):05d}"
                )
                if trace_name in grp:
                    del grp[trace_name]
                grp.create_dataset(trace_name, data=x, compression="gzip", compression_opts=1)
                rows.append(
                    {
                        "trace_name": trace_name,
                        "event_id": ev.get("event_id", ""),
                        "origin_time": ev.origin_time,
                        "src_lat": float(ev.src_lat),
                        "src_lon": float(ev.src_lon),
                        "depth_km": float(ev.depth_km) if pd.notna(ev.depth_km) else float("nan"),
                        "mag": float(ev.mag),
                        "mag_type": ev.get("mag_type", ""),
                        "network": site.split(".")[0],
                        "station": site.split(".")[-1],
                        "site": site,
                        "rcv_lat": float(rec_sta.rcv_lat),
                        "rcv_lon": float(rec_sta.rcv_lon),
                        "dist_km": float(dist),
                        "fixed_station": True,
                        "status": "ok",
                        "source_file": path.name,
                    }
                )

    if not rows:
        raise SystemExit("No traces ingested — check zip contents / station CSV coordinates")
    panel = pd.DataFrame(rows).drop_duplicates("trace_name")
    # mark fixed by count
    counts = panel.groupby("site").size()
    keep_sites = counts[counts >= args.min_station_traces].index
    panel["fixed_station"] = panel["site"].isin(keep_sites)
    panel.to_csv(out / "panel_downloaded.csv", index=False)
    summary = {
        "n_traces": int(len(panel)),
        "n_sites": int(panel["site"].nunique()),
        "n_fixed_sites": int(panel.loc[panel["fixed_station"], "site"].nunique()),
        "dist_km": [args.dist_min, args.dist_max],
        "note": "Acceleration integrated to velocity when HN/HG; ceilings applied at labeling",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
