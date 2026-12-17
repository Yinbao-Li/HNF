#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download DANDI:000458 via REST API (works on Python 3.8; no dandi>=0.74)."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data/dandi/000458")
    p.add_argument("--dandiset", default="000458")
    p.add_argument("--version", default="0.230317.0039")
    p.add_argument("--max-assets", type=int, default=3,
                   help="Max NWB files to fetch; 0 = all assets in listing")
    p.add_argument("--page-size", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = (
        f"https://api.dandiarchive.org/api/dandisets/{args.dandiset}/"
        f"versions/{args.version}/assets/?page_size={args.page_size}"
    )
    req = urllib.request.Request(api, headers={"Accept": "application/json", "User-Agent": "pnf-nmi"})
    with urllib.request.urlopen(req, timeout=180) as r:
        payload = json.load(r)
    results = payload.get("results", [])
    files = []
    n = 0
    for a in results:
        path = a.get("path", "")
        if not path.endswith(".nwb"):
            continue
        aid = a.get("asset_id")
        download = f"https://api.dandiarchive.org/api/assets/{aid}/download/"
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[dandi] {path}", flush=True)
        if not dest.exists() or dest.stat().st_size < 1000:
            urllib.request.urlretrieve(download, dest)
        print(f"  size={dest.stat().st_size}", flush=True)
        files.append(path)
        n += 1
        if args.max_assets and n >= args.max_assets:
            break
    man = {"dandiset": args.dandiset, "version": args.version, "files": files, "n_files": len(files)}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
