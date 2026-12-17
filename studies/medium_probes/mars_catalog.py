#!/usr/bin/env python3
"""Parse the MQS V14 Mars-extended QuakeML into a flat pick table.

One row per manual onset pick (P/S/Pg/Sg/PP/SS/Pdiff) with event name, MQS event
type, preferred-origin quality, pick time and stated uncertainty.

  python studies/medium_probes/mars_catalog.py --catalog data/mars/events_mars_extended_multiorigin_v14_2023-01-01.cxml \
      --output data/mars/mqs_v14_picks.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from lxml import etree

NS = {
    "q": "http://quakeml.org/xmlns/bed/1.2",
    "mars": "http://quakeml.org/xmlns/bed/1.2/mars",
}
ONSET_PHASES = {"P", "S", "Pg", "Sg", "PP", "SS", "Pdiff"}
WINDOW_PHASES = {"start", "end", "noise_start", "noise_end"}


def _text(el, path: str) -> str | None:
    hit = el.find(path, NS)
    return None if hit is None or hit.text is None else hit.text.strip()


def parse(path: Path) -> list[dict]:
    rows = []
    root = etree.parse(str(path)).getroot()
    for ev in root.iterfind(".//q:event", NS):
        name = None
        for d in ev.iterfind("q:description", NS):
            if _text(d, "q:type") == "earthquake name":
                name = _text(d, "q:text")
        etype = (_text(ev, "mars:type") or "").split("#")[-1]
        pref = _text(ev, "q:preferredOriginID")
        quality = None
        pref_picks: set[str] = set()
        for org in ev.iterfind("q:origin", NS):
            if org.get("publicID") == pref:
                quality = (_text(org, "mars:locationQuality") or "").split("#")[-1] or None
                pref_picks = {_text(a, "q:pickID") for a in org.iterfind("q:arrival", NS)}
        for pk in ev.iterfind("q:pick", NS):
            phase = _text(pk, "q:phaseHint")
            if phase not in ONSET_PHASES | WINDOW_PHASES:
                continue
            wf = pk.find("q:waveformID", NS)
            rows.append({
                "event": name,
                "event_id": ev.get("publicID").split("/")[-1],
                "type": etype,
                "quality": quality,
                "phase": phase,
                "preferred": int(pk.get("publicID") in pref_picks),
                "time": _text(pk, "q:time/q:value"),
                "unc_lo": _text(pk, "q:time/q:lowerUncertainty"),
                "unc_hi": _text(pk, "q:time/q:upperUncertainty"),
                "channel": None if wf is None else wf.get("channelCode"),
                "location": None if wf is None else wf.get("locationCode"),
                "filter": _text(pk, "q:filterID"),
            })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path,
                   default=Path("data/mars/events_mars_extended_multiorigin_v14_2023-01-01.cxml"))
    p.add_argument("--output", type=Path, default=Path("data/mars/mqs_v14_picks.csv"))
    args = p.parse_args()
    rows = parse(args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    onset = [r for r in rows if r["phase"] in ONSET_PHASES]
    print(f"{len(onset)} onset picks from {len({r['event'] for r in onset})} events → {args.output}")
    c = Counter((r["type"], r["quality"], r["phase"]) for r in onset)
    for k, v in sorted(c.items()):
        print(f"  {k[0]:<22} {k[1]!s:<4} {k[2]:<6} {v}")


if __name__ == "__main__":
    main()
