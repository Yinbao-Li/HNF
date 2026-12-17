#!/usr/bin/env python3
"""Aggregate envelope learning curves and apply the pre-registered gates (docs/propagation_dynamics/NMI_ENVELOPE_LC_PREREG.md)."""
import glob, json
import numpy as np, pandas as pd
R = pd.DataFrame([json.load(open(f)) for f in glob.glob("results/nmi_envelope_lc/runs/*.json")])
pd.set_option("display.width", 220)
out = {}
for task, phys, base_nn, base_simple in (("T2", ["P_moveout", "P_interstation"], ["NP"], ["IDW", "nearest"]),
                                          ("T1", ["P_moveout", "P_interstation"], ["TCN", "GNN"], ["persist"])):
    d = R[R.task == task]
    if d.empty: continue
    tab = d.pivot_table(index="model", columns="n", values="test_mse", aggfunc=["mean", "std"])
    print(f"\n== {task}: test MSE mean (std) over seeds"); print(tab.round(4).to_string())
    gates = {}
    for n in (16, 64):
        dn = d[d.n == n]
        # physics model selected on validation (mean over seeds)
        pv = dn[dn.model.isin(phys)].groupby("model").val_mse.mean()
        if pv.empty: continue
        p_sel = pv.idxmin()
        P = dn[dn.model == p_sel].set_index("seed").test_mse
        ok_nn, detail = True, {}
        for b in base_nn:
            Bm = dn[dn.model == b].set_index("seed").test_mse
            common = P.index.intersection(Bm.index)
            imp = 1 - P[common].mean() / Bm[common].mean()
            seeds_ok = bool((P[common] < Bm[common]).all())
            detail[b] = dict(improvement=float(imp), all_seeds=seeds_ok)
            ok_nn &= (imp >= 0.10) and seeds_ok
        ok_simple = all(P.mean() < dn[dn.model == b].test_mse.mean() for b in base_simple)
        gates[n] = dict(physics_selected=p_sel, vs_learned=detail, beats_simple=bool(ok_simple), passed=bool(ok_nn and ok_simple))
        print(f"  n={n}: physics={p_sel}; vs learned {detail}; beats {base_simple}: {ok_simple} -> {'PASS' if gates[n]['passed'] else 'FAIL'}")
    verdict = "PASS" if gates and all(g["passed"] for g in gates.values()) else "FAIL"
    print(f"  {task} gate ({'primary' if task == 'T2' else 'secondary'}): {verdict}")
    out[task] = dict(gates=gates, verdict=verdict, table=json.loads(d.groupby(["model", "n"]).test_mse.agg(["mean", "std", "count"]).reset_index().to_json(orient="records")))
    pp = d[d.model.str.startswith("P_") & d.params.notna()]
    for m, g in pp.groupby("model"):
        P = pd.DataFrame(list(g.params)); P["n"] = g.n.values
        print(f"  {m} learned physical parameters (mean over seeds):"); print(P.groupby("n").mean().round(3).to_string())
json.dump(out, open("results/nmi_envelope_lc/AGGREGATE.json", "w"), indent=1)
