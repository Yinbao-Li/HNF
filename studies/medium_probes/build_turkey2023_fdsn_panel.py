#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a Kahramanmaraş 2023 local-earthquake panel from public FDSN.

Protocol (SI H)
---------------
- Catalog: EMSC (dense aftershock coverage); USGS used only as magnitude sanity.
- Waveforms: KO network via KOERI EIDA (HH/BH preferred).
- Windows: 60 s at native ~100 Hz, start ≈ P_pred − 5 s (iasp91), matching STEAD
  length used by the frozen run-28 Huygens–Fresnel picker.
- Distance gate: 20–120 km (same as SoCal / Cascadia discovery panels).
- No facies ceilings are tuned here; this script only downloads + catalogs.

Resume-safe: existing HDF5 keys are skipped.

Example
-------
  PYTHONPATH=. python studies/medium_probes/build_turkey2023_fdsn_panel.py \\
    --output-dir data/turkey2023_ko \\
    --max-traces 8000 --min-station-traces 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import UTCDateTime, Stream
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Türkiye 2023 KO FDSN panel")
    p.add_argument("--output-dir", default="data/turkey2023_ko")
    p.add_argument("--t0", default="2023-02-06T00:00:00")
    p.add_argument("--t1", default="2023-05-01T00:00:00")
    p.add_argument("--min-mag", type=float, default=3.0)
    p.add_argument("--lat-min", type=float, default=35.5)
    p.add_argument("--lat-max", type=float, default=39.5)
    p.add_argument("--lon-min", type=float, default=35.0)
    p.add_argument("--lon-max", type=float, default=40.5)
    p.add_argument("--dist-min", type=float, default=20.0)
    p.add_argument("--dist-max", type=float, default=120.0)
    p.add_argument("--pre-p-sec", type=float, default=5.0)
    p.add_argument("--window-sec", type=float, default=60.0)
    p.add_argument("--target-sr", type=float, default=100.0)
    p.add_argument("--max-traces", type=int, default=8000)
    p.add_argument("--min-station-traces", type=int, default=20)
    p.add_argument("--max-per-station", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sleep-s", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--catalog-only", action="store_true")
    p.add_argument(
        "--reuse-panel",
        action="store_true",
        default=True,
        help="Reuse panel_selection.csv if present (stable resume)",
    )
    p.add_argument("--no-reuse-panel", action="store_false", dest="reuse_panel")
    return p.parse_args()


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0] / 1000.0


def fetch_catalog(args: argparse.Namespace) -> pd.DataFrame:
    emsc = Client("EMSC", timeout=args.timeout)
    cat = emsc.get_events(
        starttime=UTCDateTime(args.t0),
        endtime=UTCDateTime(args.t1),
        minmagnitude=args.min_mag,
        minlatitude=args.lat_min,
        maxlatitude=args.lat_max,
        minlongitude=args.lon_min,
        maxlongitude=args.lon_max,
        limit=20000,
        orderby="time-asc",
    )
    rows = []
    for ev in cat:
        o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        if o is None or m is None:
            continue
        if o.latitude is None or o.longitude is None or o.time is None:
            continue
        depth = float(o.depth) / 1000.0 if o.depth is not None else float("nan")
        rows.append(
            {
                "event_id": str(ev.resource_id),
                "origin_time": o.time.datetime.isoformat(),
                "src_lat": float(o.latitude),
                "src_lon": float(o.longitude),
                "depth_km": depth,
                "mag": float(m.mag),
                "mag_type": str(m.magnitude_type or ""),
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["origin_time", "src_lat", "src_lon"])
    print(f"[catalog] EMSC events kept={len(df)} mag∈[{df.mag.min():.1f},{df.mag.max():.1f}]", flush=True)
    return df


def fetch_stations(args: argparse.Namespace) -> pd.DataFrame:
    ko = Client("KOERI", timeout=args.timeout)
    inv = ko.get_stations(
        network="KO",
        channel="HH?,BH?",
        minlatitude=args.lat_min - 1.0,
        maxlatitude=args.lat_max + 1.0,
        minlongitude=args.lon_min - 1.5,
        maxlongitude=args.lon_max + 1.5,
        starttime=UTCDateTime(args.t0),
        endtime=UTCDateTime(args.t1),
        level="channel",
    )
    rows = []
    for net in inv:
        for sta in net:
            bands = sorted({ch.code[:2] for ch in sta.channels})
            pref = "HH" if "HH" in bands else ("BH" if "BH" in bands else bands[0])
            rows.append(
                {
                    "network": net.code,
                    "station": sta.code,
                    "rcv_lat": float(sta.latitude),
                    "rcv_lon": float(sta.longitude),
                    "site": f"{net.code}.{sta.code}",
                    "pref_band": pref,
                }
            )
    sdf = pd.DataFrame(rows).drop_duplicates("site")
    print(f"[stations] KO HH/BH sites={len(sdf)}", flush=True)
    return sdf


def build_candidates(events: pd.DataFrame, stations: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for _, e in events.iterrows():
        for _, s in stations.iterrows():
            d = _haversine_km(e.src_lat, e.src_lon, s.rcv_lat, s.rcv_lon)
            if args.dist_min <= d <= args.dist_max:
                rows.append(
                    {
                        **e.to_dict(),
                        **s.to_dict(),
                        "dist_km": float(d),
                    }
                )
    cand = pd.DataFrame(rows)
    print(f"[pairs] distance-gated candidates={len(cand)}", flush=True)
    return cand


def select_panel(cand: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Prefer high-count stations; cap per station; stratified by magnitude."""
    rng = np.random.default_rng(args.seed)
    site_n = cand.groupby("site").size()
    keep_sites = site_n[site_n >= args.min_station_traces].index
    sub = cand[cand["site"].isin(keep_sites)].copy()
    sub["fixed_station"] = True  # aftershock panel: multi-trace fixed sites
    print(
        f"[select] sites≥{args.min_station_traces}: {len(keep_sites)}; pairs={len(sub)}",
        flush=True,
    )

    # Cap per station
    parts = []
    for site, g in sub.groupby("site"):
        if len(g) <= args.max_per_station:
            parts.append(g)
            continue
        # prefer mid-distance, mid-mag diversity via stratified bins
        g = g.copy()
        g["mag_bin"] = pd.cut(g["mag"], bins=[0, 3.5, 4.0, 4.5, 5.0, 10], labels=False)
        take = []
        per = max(1, args.max_per_station // max(int(g["mag_bin"].nunique()), 1))
        for _, gg in g.groupby("mag_bin"):
            n = min(len(gg), per)
            take.append(gg.iloc[rng.choice(len(gg), size=n, replace=False)])
        picked = pd.concat(take).drop_duplicates()
        if len(picked) < args.max_per_station:
            remain = g.drop(index=picked.index, errors="ignore")
            need = min(len(remain), args.max_per_station - len(picked))
            if need > 0:
                picked = pd.concat([picked, remain.iloc[rng.choice(len(remain), size=need, replace=False)]])
        parts.append(picked.iloc[: args.max_per_station])
    panel = pd.concat(parts, ignore_index=True) if parts else sub.iloc[:0]

    if len(panel) > args.max_traces:
        # keep all sites represented: proportional downsample
        keep_idx = []
        for site, g in panel.groupby("site"):
            n = max(args.min_station_traces, int(round(args.max_traces * len(g) / len(panel))))
            n = min(len(g), n)
            keep_idx.extend(g.iloc[rng.choice(len(g), size=n, replace=False)].index.tolist())
        panel = panel.loc[sorted(set(keep_idx))]
        if len(panel) > args.max_traces:
            panel = panel.iloc[rng.choice(len(panel), size=args.max_traces, replace=False)]

    panel = panel.reset_index(drop=True)
    # Deterministic IDs so re-runs resume against the same HDF5 keys.
    panel["trace_name"] = [
        f"{r.network}.{r.station}_{pd.Timestamp(r.origin_time).strftime('%Y%m%d%H%M%S')}_"
        f"{int(round(float(r.dist_km) * 10)):05d}"
        for r in panel.itertuples(index=False)
    ]
    panel = panel.drop_duplicates("trace_name").reset_index(drop=True)
    print(
        f"[select] panel={len(panel)} sites={panel['site'].nunique()} "
        f"dist∈[{panel.dist_km.min():.1f},{panel.dist_km.max():.1f}]",
        flush=True,
    )
    return panel


def _pred_p_arrival(model: TauPyModel, depth_km: float, dist_km: float, origin: UTCDateTime) -> UTCDateTime:
    depth = float(depth_km) if np.isfinite(depth_km) and depth_km >= 0 else 10.0
    depth = min(depth, 600.0)
    deg = locations2degrees(0.0, 0.0, 0.0, dist_km / 111.19)  # approx; better use km→deg
    deg = dist_km / 111.19
    try:
        arrs = model.get_travel_times(source_depth_in_km=depth, distance_in_degree=deg, phase_list=["P", "p", "Pn"])
        if arrs:
            return origin + float(arrs[0].time)
    except Exception:
        pass
    # constant Vp≈6 km/s fallback
    return origin + dist_km / 6.0


def _stream_to_3c(st: Stream, target_sr: float, n_samples: int) -> np.ndarray | None:
    if len(st) == 0:
        return None
    st = st.copy()
    st.merge(method=1, fill_value=0)
    # pick Z,N,E-ish
    comps = {}
    for tr in st:
        ch = tr.stats.channel[-1].upper()
        if ch in ("Z", "N", "E", "1", "2"):
            comps[ch] = tr
    if "Z" not in comps:
        return None
    # map 1/2 -> N/E if needed
    if "N" not in comps and "1" in comps:
        comps["N"] = comps["1"]
    if "E" not in comps and "2" in comps:
        comps["E"] = comps["2"]
    if "N" not in comps or "E" not in comps:
        # duplicate Z as weak fallback — reject instead (need true 3C for PNF)
        return None
    arrs = []
    for key in ("E", "N", "Z"):
        tr = comps[key].copy()
        if abs(float(tr.stats.sampling_rate) - target_sr) > 0.1:
            tr.resample(target_sr)
        tr.detrend("demean")
        data = np.asarray(tr.data, dtype=np.float64)
        if data.size < n_samples:
            pad = np.zeros(n_samples - data.size, dtype=np.float64)
            data = np.concatenate([data, pad])
        arrs.append(data[:n_samples])
    x = np.stack(arrs, axis=-1)  # T,3  (E,N,Z) — STEAD-like
    # peak normalize like SeisBench optional; STEAD labeler uses z-score per channel
    return x.astype(np.float32)


def download_waveforms(panel: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    h5_path = out_dir / "waveforms.hdf5"
    meta_path = out_dir / "download_log.csv"
    n_samples = int(round(args.window_sec * args.target_sr))
    # Constant-velocity P prediction is sufficient for 60 s local windows and
    # avoids TauPyModel thread-safety / startup cost on thousands of paths.
    vp_km_s = 6.0

    done = set()
    if h5_path.is_file() and h5_path.stat().st_size > 200:
        try:
            with h5py.File(h5_path, "r") as h5:
                if "data" in h5:
                    done = set(h5["data"].keys())
        except Exception:
            done = set()
    print(f"[download] existing={len(done)} target={len(panel)} workers={args.workers} -> {h5_path}", flush=True)

    starts = {}
    p_preds = {}
    for rec in panel.to_dict(orient="records"):
        name = str(rec["trace_name"])
        origin = UTCDateTime(rec["origin_time"])
        dist = float(rec["dist_km"])
        p_arr = origin + max(dist / vp_km_s, 0.5)
        starts[name] = (p_arr - args.pre_p_sec, p_arr - args.pre_p_sec + args.window_sec)
        p_preds[name] = p_arr.datetime.isoformat()
    print(f"[download] window table ready n={len(starts)}", flush=True)

    todo = panel[~panel["trace_name"].astype(str).isin(done)].copy()
    cached_rows = panel[panel["trace_name"].astype(str).isin(done)].copy()
    cached_rows["status"] = "cached"

    # Reuse one Client per worker thread via thread-local would be nicer; keep simple.
    def _fetch_one(rec: dict):
        client = Client("http://eida.koeri.boun.edu.tr", timeout=args.timeout)
        name = str(rec["trace_name"])
        start, end = starts[name]
        band = str(rec.get("pref_band") or "HH")
        try:
            st = client.get_waveforms(rec["network"], rec["station"], "*", f"{band}?", start, end)
            x = _stream_to_3c(st, args.target_sr, n_samples)
            if x is None:
                return name, None, "no_3c", None
            return name, x, "ok", p_preds[name]
        except Exception as exc:
            return name, None, f"fail:{type(exc).__name__}", None

    rows = cached_rows.to_dict(orient="records")
    ok = int(len(cached_rows))
    fail = 0
    t0 = time.time()
    pending = todo.to_dict(orient="records")
    batch = 100
    workers = max(1, int(args.workers))

    with h5py.File(h5_path, "a") as h5:
        grp = h5.require_group("data")
        for b0 in range(0, len(pending), batch):
            chunk = pending[b0 : b0 + batch]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_fetch_one, rec) for rec in chunk]
                for fut, rec in zip(futs, chunk):
                    name, x, status, p_pred = fut.result()
                    out_rec = dict(rec)
                    out_rec["status"] = status
                    if p_pred:
                        out_rec["p_pred"] = p_pred
                    if x is not None:
                        if name in grp:
                            del grp[name]
                        grp.create_dataset(name, data=x, compression="gzip", compression_opts=1)
                        ok += 1
                    else:
                        fail += 1
                    rows.append(out_rec)
            done_n = b0 + len(chunk)
            rate = done_n / max(time.time() - t0, 1e-6)
            print(
                f"[download] {done_n}/{len(pending)} total_ok={ok} fail={fail} ({rate:.2f} tr/s)",
                flush=True,
            )
            h5.flush()

    log = pd.DataFrame(rows)
    log.to_csv(meta_path, index=False)
    print(f"[download] done ok={ok} fail={fail} -> {meta_path}", flush=True)
    return log


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "build_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    panel_path = out / "panel_selection.csv"
    if args.reuse_panel and panel_path.is_file() and not args.catalog_only:
        panel = pd.read_csv(panel_path)
        print(f"[reuse] panel_selection.csv n={len(panel)}", flush=True)
        # refresh preferred bands if missing
        if "pref_band" not in panel.columns:
            stations = fetch_stations(args)
            panel = panel.merge(stations[["site", "pref_band"]], on="site", how="left")
            panel["pref_band"] = panel["pref_band"].fillna("HH")
        events = pd.read_csv(out / "events_emsc.csv") if (out / "events_emsc.csv").is_file() else None
        stations = pd.read_csv(out / "stations_ko.csv") if (out / "stations_ko.csv").is_file() else None
        cand = pd.read_csv(out / "candidates.csv") if (out / "candidates.csv").is_file() else None
    else:
        events = fetch_catalog(args)
        events.to_csv(out / "events_emsc.csv", index=False)
        stations = fetch_stations(args)
        stations.to_csv(out / "stations_ko.csv", index=False)
        cand = build_candidates(events, stations, args)
        cand.to_csv(out / "candidates.csv", index=False)
        panel = select_panel(cand, args)
        if "pref_band" not in panel.columns and "pref_band" in stations.columns:
            panel = panel.merge(stations[["site", "pref_band"]], on="site", how="left")
        panel.to_csv(panel_path, index=False)

    if args.catalog_only:
        print("[catalog-only] skip waveform download", flush=True)
        return

    log = download_waveforms(panel, args, out)
    ok = log[log["status"].isin(["ok", "cached"])].copy()
    ok.to_csv(out / "panel_downloaded.csv", index=False)
    summary = {
        "n_events": int(len(events)) if events is not None else None,
        "n_stations": int(len(stations)) if stations is not None else None,
        "n_candidates": int(len(cand)) if cand is not None else None,
        "n_panel": int(len(panel)),
        "n_downloaded_ok": int(len(ok)),
        "sites_ok": int(ok["site"].nunique()) if len(ok) else 0,
        "protocol": {
            "catalog": "EMSC",
            "waveforms": "KOERI FDSN KO HH/BH",
            "dist_km": [args.dist_min, args.dist_max],
            "window_sec": args.window_sec,
            "ceilings": "not applied at download (frozen at labeling)",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
