#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end runner after waveforms exist: label → structure → same-station → q_c.

Example
-------
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python studies/medium_probes/run_turkey2023_structure_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", default="data/turkey2023_ko")
    p.add_argument("--label-dir", default="outputs/shape_labels_expanded/turkey2023")
    p.add_argument("--out-dir", default="outputs/structure_residual_turkey2023")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--skip-label", action="store_true")
    return p.parse_args()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(_REPO))


def main() -> None:
    args = parse_args()
    panel = Path(args.panel_dir)
    if not (panel / "panel_downloaded.csv").is_file() and not (panel / "waveforms.hdf5").is_file():
        raise SystemExit("waveforms not ready — run build_turkey2023_fdsn_panel.py first")

    if not args.skip_label:
        run(
            [
                sys.executable,
                "studies/medium_probes/label_turkey2023_shape.py",
                "--panel-dir",
                str(panel),
                "--output-dir",
                args.label_dir,
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
            ]
        )

    run(
        [
            sys.executable,
            "common/analyze_structure_residual_anomalies.py",
            "--traces",
            f"{args.label_dir}/traces_labeled.csv",
            "--faults",
            "assets/geo/gem_faults_anatolia.geojson",
            "--faults-offshore",
            "assets/geo/_none_offshore.geojson",
            "--region",
            "turkey2023",
            "--output-dir",
            args.out_dir,
            "--dist-min",
            "20",
            "--dist-max",
            "120",
            "--ridge",
            "8",
        ]
    )

    run(
        [
            sys.executable,
            "studies/medium_probes/validate_structure_anomaly_cells.py",
            "--traces",
            f"{args.out_dir}/traces_with_structure.csv",
            "--top",
            f"{args.out_dir}/top_anomalies.csv",
            "--output-dir",
            args.out_dir,
        ]
    )

    run(
        [
            sys.executable,
            "studies/medium_probes/compare_beta_vs_classical_qc_external.py",
            "--traces",
            f"{args.out_dir}/traces_with_structure.csv",
            "--waveforms",
            str(panel / "waveforms.hdf5"),
            "--top",
            f"{args.out_dir}/top_anomalies.csv",
            "--output-dir",
            args.out_dir,
        ]
    )

    # write protocol lock note
    note = {
        "ceilings": {
            "peak_thr": 1.0,
            "coda_fast": -0.198,
            "coda_slow": -0.113,
            "onset_hi": 0.877,
            "onset_lo": 0.733,
        },
        "claim_type": "pipeline_transfer",
        "not_claimed": "SoCal Salton geography transferred to Anatolia",
        "independence_cubes": "unavailable (no Berg/Lin-equivalent for SE Türkiye in this study); classical q_c only",
    }
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "PROTOCOL.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(f"[done] {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
