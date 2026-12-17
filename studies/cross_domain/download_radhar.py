#!/usr/bin/env python3
"""Download RadHAR public mmWave dataset (nesl/RadHAR).

Clones only the ``Data/`` tree (~93 min FMCW point-cloud recordings, TI IWR1443).

  python studies/cross_domain/download_radhar.py --output-dir data/radhar

Citation:
  Singh et al., RadHAR, ACM mmNets 2019.
  https://doi.org/10.1145/3349624.3356768
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("data/radhar"))
    p.add_argument("--repo", default="https://github.com/nesl/RadHAR.git")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir
    data = out / "Data"
    if data.is_dir() and any(data.rglob("*.txt")):
        n = len(list(data.rglob("*.txt")))
        print(f"[radhar] already present: {n} txt files under {data}", flush=True)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not data.exists():
        import shutil
        shutil.rmtree(out, ignore_errors=True)

    print(f"[radhar] cloning {args.repo} → {out}", flush=True)
    subprocess.check_call(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", args.repo, str(out)],
    )
    subprocess.check_call(["git", "sparse-checkout", "set", "Data"], cwd=str(out))
    subprocess.check_call(["git", "checkout"], cwd=str(out))

    n = len(list(data.rglob("*.txt"))) if data.is_dir() else 0
    man = {
        "dataset": "RadHAR",
        "citation": "10.1145/3349624.3356768",
        "url": "https://github.com/nesl/RadHAR",
        "n_txt_files": n,
        "activities": ["boxing", "jack", "jump", "squats", "walk"],
        "sensor": "TI IWR1443BOOST FMCW 77-81 GHz",
        "rate_hz": 30,
    }
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2), flush=True)
    if n == 0:
        sys.exit("RadHAR clone finished but no .txt files found — check network / sparse checkout")


if __name__ == "__main__":
    main()
