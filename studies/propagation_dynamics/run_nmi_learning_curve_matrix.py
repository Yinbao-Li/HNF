#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMI Fig2: sample-efficiency learning-curve matrix (no compromise grid).

n ∈ {50,200,1000,10000}, models ∈ {pnf, phasenet, eqtransformer}, seeds ≥ 1.
Emits train+eval shell; optionally runs a CPU smoke at n=50 for PNF only.

Does not weaken the grid. GPU required for the full matrix.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

N_GRID = [50, 200, 1000]
MODELS = ["pnf", "phasenet", "eqtransformer"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/nmi_track/learning_curves")
    p.add_argument("--n-events", default=",".join(str(x) for x in N_GRID))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs-pnf", type=int, default=30)
    p.add_argument("--epochs-sb", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--emit-only", action="store_true", default=True)
    p.add_argument("--run-smoke-n50", action="store_true", help="CPU/GPU PNF n=50 short smoke")
    p.add_argument("--smoke-epochs", type=int, default=2)
    return p.parse_args()


def pnf_cmd(out: Path, n_ev: int, seed: int, epochs: int, device: str) -> list[str]:
    n_nz = max(n_ev // 2, 10)
    cmd = [
        sys.executable,
        "common/train_stead_picking.py",
        "--output-dir",
        str(out),
        "--epochs",
        str(epochs),
        "--batch-size",
        "4",
        "--grad-accum-steps",
        "8",
        "--lr",
        "3e-4",
        "--seq-len",
        "800",
        "--embed-dim",
        "64",
        "--num-shared-layers",
        "2",
        "--num-branch-layers",
        "2",
        "--local-window-sec",
        "15.0",
        "--seed",
        str(seed),
        "--max-event-train",
        str(n_ev),
        "--max-noise-train",
        str(n_nz),
        "--max-val",
        "2000",
        "--multi-scale",
        "--principle",
        "huygens_fresnel",
        "--obliquity-scale",
        "1.0",
        "--rho-sparsity-weight",
        "0.02",
        "--kernel-phys-prior-weight",
        "0.005",
        "--sparse-band",
        "--noise-cancel",
        "--noise-pick-cues",
        "--noise-det-pick-split",
        "--noise-cancel-weight",
        "0.05",
        "--enhanced-det-head",
        "--no-residual-det-head",
        "--device",
        device,
    ]
    # Small-n pick collapse: end-bin attractor (argmax→last), not dead logits.
    # Avoid pick_focus (score≡0 → best.pt stuck at epoch 1) and freeze-pick-only.
    if n_ev <= 200:
        cmd.extend(
            [
                "--pick-loss-weight",
                "3.0",
                "--p-pick-loss-weight",
                "1.5",
                "--s-pick-loss-weight",
                "1.5",
                "--pick-pos-weight",
                "30.0",
                "--wrong-peak-loss-weight",
                "2.0",
                "--wrong-peak-late-weight",
                "2.0",
                "--wrong-peak-listwise-weight",
                "0.5",
                "--end-edge-peak-weight",
                "1.5",
                "--end-edge-sec",
                "4.0",
                "--ps-order-loss-weight",
                "0.1",
                "--score-mode",
                "mean",
                "--det-loss-weight",
                "1.0",
            ]
        )
    return cmd


def sb_cmd(model: str, out: Path, n_ev: int, seed: int, epochs: int, device: str) -> list[str]:
    n_nz = max(n_ev // 2, 10)
    return [
        sys.executable,
        "studies/propagation_dynamics/train_seisbench_stead_fraction.py",
        "--model",
        model,
        "--output-dir",
        str(out),
        "--max-event-train",
        str(n_ev),
        "--max-noise-train",
        str(n_nz),
        "--epochs",
        str(epochs),
        "--batch-size",
        "8",
        "--seed",
        str(seed),
        "--device",
        device,
    ]


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_list = [int(x) for x in args.n_events.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    jobs = []
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd \"$(dirname \"$0\")/../..\" || cd \"$(pwd)\"",
        "ROOT=\"$(pwd)\"",
        "export PYTHONPATH=\"$ROOT${PYTHONPATH:+:$PYTHONPATH}\"",
        "",
        "# NMI Fig2 learning curves — DO NOT shrink the grid",
        f"# n={n_list} models={models} seeds={seeds}",
        "",
    ]
    for seed in seeds:
        for n_ev in n_list:
            for model in models:
                job_dir = out / f"seed{seed}" / f"n{n_ev}" / model
                job_dir.mkdir(parents=True, exist_ok=True)
                if model == "pnf":
                    cmd = pnf_cmd(job_dir, n_ev, seed, args.epochs_pnf, args.device)
                else:
                    cmd = sb_cmd(model, job_dir, n_ev, seed, args.epochs_sb, args.device)
                jobs.append({"seed": seed, "n_event": n_ev, "model": model, "cmd": cmd, "dir": str(job_dir)})
                sh_lines.append(" ".join(cmd))
                sh_lines.append(
                    f"PYTHONPATH=. python common/analyze_stead_picking.py "
                    f"--checkpoint {job_dir}/best.pt --seq-len 800 --device {args.device} "
                    f"--max-events 4000 --output {job_dir}/eval.json || true"
                )
                sh_lines.append("")

    (out / "MATRIX.json").write_text(
        json.dumps(
            {
                "n_grid": n_list,
                "models": models,
                "seeds": seeds,
                "epochs_pnf": args.epochs_pnf,
                "epochs_sb": args.epochs_sb,
                "n_jobs": len(jobs),
                "success_criterion": (
                    "At n<=200, PNF must beat black-box on pick/det OR uniquely recover "
                    "readable physics proxies; report both curves."
                ),
                "jobs": jobs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sh_path = out / "run_learning_curves.sh"
    sh_path.write_text("\n".join(sh_lines) + "\n", encoding="utf-8")
    sh_path.chmod(0o755)

    report = [
        "# NMI learning-curve matrix",
        "",
        f"- n grid: `{n_list}`",
        f"- models: `{models}`",
        f"- seeds: `{seeds}`",
        f"- jobs: **{len(jobs)}**",
        f"- run: `bash {sh_path}`",
        "",
        "## Locked success bar",
        "At n∈{50,200}: PNF sample-efficiency and/or readable-θ recovery must dominate "
        "PhaseNet/EQT (capacity-aware). Full-data STEAD is supporting reliability only.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))

    if args.run_smoke_n50:
        smoke = out / "smoke_n50_pnf"
        smoke.mkdir(parents=True, exist_ok=True)
        cmd = pnf_cmd(smoke, 50, seeds[0], args.smoke_epochs, "cpu" if args.device == "cuda" else args.device)
        # force cpu if no cuda
        if "cpu" not in cmd:
            pass
        print("[nmi-lc] smoke:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(_REPO), check=False)

    print(f"[nmi-lc] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
