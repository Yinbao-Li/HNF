#!/usr/bin/env python3
"""Download InSight VBB (XB.ELYSE.02.BH[UVW], 20 sps) around every MQS event with onset picks.

Each event segment spans [first pick/start − pre, last onset pick + post] and is stored
rotated to ZNE (obspy, station inventory) as data/mars/wave/<event>.mseed.

  python studies/medium_probes/mars_download.py --picks data/mars/mqs_v14_picks.csv --out data/mars/wave
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime, read_inventory
from obspy.clients.fdsn import Client

ONSET = {"P", "S", "Pg", "Sg", "PP", "SS", "Pdiff"}


def segments(picks: pd.DataFrame, pre: float, post: float) -> list[tuple[str, UTCDateTime, UTCDateTime]]:
    out = []
    for ev, x in picks.groupby("event"):
        on = x[x.phase.isin(ONSET)]
        if on.empty:
            continue
        t_on = [UTCDateTime(t) for t in on.time]
        t_start = [UTCDateTime(t) for t in x[x.phase == "start"].time]
        t0 = min(t_on + t_start) - pre
        t1 = max(t_on) + post
        out.append((ev, t0, t1))
    return out


def fetch(client: Client, inv, ev: str, t0: UTCDateTime, t1: UTCDateTime, out: Path) -> str:
    path = out / f"{ev}.mseed"
    if path.exists():
        return f"{ev} cached"
    st = client.get_waveforms("XB", "ELYSE", "02", "BH?", t0, t1)
    st.merge(method=1, fill_value=0)
    st.rotate("->ZNE", inventory=inv, components=("UVW",))
    st.write(str(path), format="MSEED")
    return f"{ev} {len(st)} traces"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--picks", type=Path, default=Path("data/mars/mqs_v14_picks.csv"))
    p.add_argument("--out", type=Path, default=Path("data/mars/wave"))
    p.add_argument("--pre", type=float, default=300.0)
    p.add_argument("--post", type=float, default=120.0)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = Client(base_url="https://service.earthscope.org")
    inv_path = args.out.parent / "elyse_02_bh.xml"
    if inv_path.exists():
        inv = read_inventory(str(inv_path))
    else:
        inv = client.get_stations(network="XB", station="ELYSE", location="02", channel="BH?", level="response")
        inv.write(str(inv_path), format="STATIONXML")
    segs = segments(pd.read_csv(args.picks), args.pre, args.post)
    print(f"{len(segs)} event segments", flush=True)
    ok = fail = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, client, inv, *s, args.out): s[0] for s in segs}
        for f in as_completed(futs):
            try:
                f.result()
                ok += 1
            except Exception as e:  # noqa: BLE001
                fail += 1
                print(f"[fail] {futs[f]}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            if (ok + fail) % 50 == 0:
                print(f"  {ok + fail}/{len(segs)} (fail {fail})", flush=True)
    print(f"[done] ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
