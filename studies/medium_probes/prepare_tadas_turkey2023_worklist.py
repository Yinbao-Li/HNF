#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a TADAS download worklist from EMSC events (human-assisted AFAD fetch).

AFAD TADAS does not expose a stable public bulk API from this environment.
This script writes the exact event list / station targets required for the
locked hardening protocol so downloads are complete and non-ad-hoc.

Example
-------
  PYTHONPATH=. python studies/medium_probes/prepare_tadas_turkey2023_worklist.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from obspy.clients.fdsn import Client
from obspy import UTCDateTime


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--events", default="data/turkey2023_ko/events_emsc.csv")
    p.add_argument("--output-dir", default="data/turkey2023_tadas")
    p.add_argument("--min-mag", type=float, default=3.5)
    p.add_argument("--max-events", type=int, default=400)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_zips").mkdir(exist_ok=True)

    ev = pd.read_csv(args.events)
    ev["mag"] = pd.to_numeric(ev["mag"], errors="coerce")
    ev = ev[ev["mag"] >= args.min_mag].sort_values("mag", ascending=False).head(args.max_events)
    ev.to_csv(out / "events_for_tadas.csv", index=False)

    # Best-effort TK station coordinates via ORFEUS / fedcatalog-like FDSN
    rows = []
    for client_name in ("ORFEUS", "KOERI"):
        try:
            c = Client(client_name, timeout=60)
            inv = c.get_stations(
                network="TK",
                channel="HN?,HG?",
                minlatitude=35.0,
                maxlatitude=40.5,
                minlongitude=34.0,
                maxlongitude=41.5,
                starttime=UTCDateTime("2023-02-06"),
                endtime=UTCDateTime("2023-05-01"),
                level="station",
            )
            for net in inv:
                for sta in net:
                    rows.append(
                        {
                            "network": net.code,
                            "station": sta.code,
                            "rcv_lat": float(sta.latitude),
                            "rcv_lon": float(sta.longitude),
                            "site": f"{net.code}.{sta.code}",
                            "source": client_name,
                        }
                    )
        except Exception as exc:
            print(f"[{client_name}] TK inventory: {exc}", flush=True)

    # Always include KO HH/BH sites already used
    ko = Path("data/turkey2023_ko/stations_ko.csv")
    if ko.is_file():
        kdf = pd.read_csv(ko)
        kdf["source"] = "KOERI-existing"
        rows.extend(kdf.to_dict(orient="records"))

    stations = pd.DataFrame(rows).drop_duplicates("site")
    stations.to_csv(out / "stations_tk.csv", index=False)

    readme = f"""# TADAS download worklist

## Events
- File: `events_for_tadas.csv` ({len(ev)} events, M≥{args.min_mag})
- Portal: https://tadas.afad.gov.tr
- For each event: download **Raw acceleration**, format **SAC** or **miniSEED**, all available TK (+ KO SM) stations in SE Türkiye.

## Drop zips here
`raw_zips/`

## Then
```bash
PYTHONPATH=. python studies/medium_probes/ingest_tadas_turkey2023_panel.py --output-dir data/turkey2023_tadas
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python studies/medium_probes/run_turkey2023_structure_pipeline.py \\
  --panel-dir data/turkey2023_tadas --label-dir outputs/shape_labels_expanded/turkey2023_tk \\
  --out-dir outputs/structure_residual_turkey2023_tk
PYTHONPATH=. python studies/medium_probes/validate_turkey2023_preregistered_provinces.py \\
  --traces outputs/structure_residual_turkey2023_tk/traces_with_structure.csv \\
  --output-dir outputs/structure_residual_turkey2023_tk
```

Do **not** retune facies ceilings. Discovery bar remains ≥8 stations.
"""
    (out / "README_DOWNLOAD.md").write_text(readme, encoding="utf-8")
    summary = {"n_events": int(len(ev)), "n_stations_csv": int(len(stations)), "min_mag": args.min_mag}
    (out / "worklist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
