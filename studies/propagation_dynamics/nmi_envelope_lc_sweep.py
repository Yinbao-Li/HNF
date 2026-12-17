#!/usr/bin/env python3
"""Run the full pre-registered grid on CPU (5 workers x 4 threads), skip finished runs."""
import itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
G = {"T2": ["P_moveout", "P_interstation", "IDW", "nearest", "NP"],
     "T1": ["P_moveout", "P_interstation", "persist", "TCN", "GNN", "huygens_alpha_repo"]}
jobs = [(t, m, n, s) for t in ("T2", "T1") for m in G[t] for n in (16, 64, 256, 1024) for s in (0, 1, 2)]
def run(j):
    t, m, n, s = j
    if os.path.exists(f"results/nmi_envelope_lc/runs/{t}_{m}_n{n}_s{s}.json"): return
    r = subprocess.run([sys.executable, "studies/propagation_dynamics/nmi_envelope_lc_run.py", "--task", t, "--model", m, "--n", str(n), "--seed", str(s), "--threads", "4"],
                       capture_output=True, text=True)
    print(t, m, n, s, (r.stdout.strip().splitlines() or [""])[-1][:200], r.stderr[-300:] if r.returncode else "", flush=True)
with ThreadPoolExecutor(5) as ex: list(ex.map(run, jobs))
print("ALL DONE", flush=True)
