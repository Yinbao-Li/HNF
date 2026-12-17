#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Driver: run full NMI learning-curve matrix on GPU with skip-existing + correct eval."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="outputs/nmi_track/learning_curves/MATRIX.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--eval-max-events", type=int, default=4000)
    p.add_argument(
        "--exclude-n",
        default="10000",
        help="comma-separated n_event values to skip (default drops 10000)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    matrix = json.loads(Path(args.matrix).read_text())
    exclude = {int(x) for x in args.exclude_n.split(",") if x.strip()}
    jobs = [j for j in matrix["jobs"] if int(j["n_event"]) not in exclude]
    print(f"[driver] {len(jobs)} jobs after excluding n in {sorted(exclude)}", flush=True)
    log = _REPO / "logs" / "nmi_learning_curves_gpu.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def run(cmd: list[str]) -> int:
        print("[run]", " ".join(cmd), flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write("CMD " + " ".join(cmd) + "\n")
            f.flush()
            p = subprocess.run(cmd, cwd=str(_REPO), stdout=f, stderr=subprocess.STDOUT)
            f.write(f"EXIT {p.returncode}\n\n")
        return p.returncode

    done = 0
    for i, job in enumerate(jobs):
        out = Path(job["dir"])
        out.mkdir(parents=True, exist_ok=True)
        best = out / "best.pt"
        metrics = out / "metrics.json"
        # SeisBench trainers may write different names
        alt = list(out.glob("*.pt")) + list(out.glob("**/best*.pt"))
        has_ckpt = best.exists() or any(p.stat().st_size > 1000 for p in alt if p.is_file())
        if args.skip_existing and has_ckpt and (
            metrics.exists()
            or (out / "eval.json").exists()
            or (out / "test_metrics.json").exists()
            or (out / "train_report.json").exists()
        ):
            print(f"[skip] {i+1}/{len(jobs)} {out}", flush=True)
            done += 1
            continue
        cmd = list(job["cmd"])
        if "--device" in cmd:
            j = cmd.index("--device")
            cmd[j + 1] = args.device
        else:
            cmd.extend(["--device", args.device])
        cmd[0] = sys.executable
        rc = run(cmd)
        if rc != 0:
            print(f"[fail-train] {out} rc={rc}", flush=True)
            continue
        if job["model"] == "pnf":
            ckpt = out / "best.pt"
            if ckpt.exists():
                ev = [
                    sys.executable,
                    "common/analyze_stead_picking.py",
                    "--checkpoint",
                    str(ckpt),
                    "--seq-len",
                    "800",
                    "--max-events",
                    str(args.eval_max_events),
                    "--output",
                    str(out / "eval.json"),
                ]
                run(ev)
        done += 1
        print(f"[done] {done}/{len(jobs)} last={out}", flush=True)

    print(f"[driver] finished {done}/{len(jobs)} — log {log}", flush=True)


if __name__ == "__main__":
    main()
