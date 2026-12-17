# -*- coding: utf-8 -*-
"""Run Huygens clinical probe per EEG band (delta/theta/alpha/beta) + regional α.

Example:
  PYTHONPATH=. python studies/eeg/run_eeg_huygens_band_clinical_probe.py \\
    --epochs-per-subject 4 --seeds 42,43,44 --device cuda
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hnf.eeg_bandpass import BAND_LIMITS_HZ

DEFAULT_BANDS = tuple(BAND_LIMITS_HZ.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bands", type=str, default=",".join(DEFAULT_BANDS))
    p.add_argument("--epochs-per-subject", type=int, default=4)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--device", type=str, default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    p.add_argument("--output-root", type=str, default="outputs/huygens_deviation")
    p.add_argument("--skip-invert", action="store_true", help="Only analyze existing band dirs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    for band in bands:
        if band not in BAND_LIMITS_HZ:
            raise ValueError(f"Unknown band {band!r}")
        out_dir = Path(args.output_root) / f"eeg_huygens_clinical_probe_{band}_v1"
        if not args.skip_invert:
            cmd = [
                sys.executable,
                str(ROOT / "studies/eeg/run_eeg_huygens_clinical_group_probe.py"),
                "--band",
                band,
                "--epochs-per-subject",
                str(args.epochs_per_subject),
                "--seeds",
                args.seeds,
                "--device",
                args.device,
                "--output-dir",
                str(out_dir),
            ]
            print(f"[band-probe] invert {band} → {out_dir}", flush=True)
            subprocess.run(cmd, check=True, cwd=str(ROOT))
        else:
            print(f"[band-probe] analyze-only {band} ← {out_dir}", flush=True)

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "studies/eeg/analyze_eeg_huygens_regional_alpha.py"),
                "--input-dir",
                str(out_dir),
                "--output-dir",
                str(out_dir / "regional_blocks"),
            ],
            check=True,
            cwd=str(ROOT),
        )
    print(f"[band-probe] finished bands={bands}")


if __name__ == "__main__":
    main()
