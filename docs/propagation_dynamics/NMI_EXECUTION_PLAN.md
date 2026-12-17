# NMI execution plan — complete issue closure

**Will execute stepwise.** Do not interrupt GPU learning curves.
Locked protocols: `NMI_DUAL_DOMAIN_ROADMAP.md`, `PNF_PHYSICAL_CAUSAL_GRAPH.md`, `PNF_PRIOR_CLOSURE.md`.

---

## Phase 0 — Dual-domain evidence spine (running / next)

| ID | Task | Exit criterion |
|----|------|----------------|
| P0.1 | Learning curves n∈{50,200,1000}×3 models×3 seeds | `AGGREGATE.md`; Fig2-ready means±seeds |
| P0.2 | Domain II: true estim pulse, longer opt, more animals, depth LFP/spikes | LOAO sparse recon beats or honestly ties classical; states as hypothesis |
| P0.3 | Invertibility v1 already PASS; keep as baseline | Correct ≻ wrong-principle on response MSE |

**Status:** P0.1 in progress (~6/27 as of last check).

---

## Phase 1 — Prior closure (your three knives) — **must ship for top venue**

| ID | Task | Tool / artifact | Exit criterion |
|----|------|-----------------|----------------|
| P1.1 | Form robustness sweep | `studies/propagation_dynamics/run_nmi_form_robustness_sweep.py` | Neighbor envelopes; θ/conclusions stable **or** sensitivity reported |
| P1.2 | \|\theta\| selection | `studies/propagation_dynamics/run_nmi_theta_model_selection.py` | Nested wave sets + rheology K via AIC/BIC/holdout; collinearity report; no fiat K=8 |
| P1.3 | Residual classifier gate | `studies/propagation_dynamics/run_nmi_residual_gate.py` | Synth: detect known misspecification vs noise; real leftovers labeled {noise, Ansatz, novelty?} — novelty only if structure∧robust∧predict |

**Order:** P1.1 → P1.2 → P1.3 (gate needs form sweep to define “robust”).

---

## Phase 2 — Causal graph operationalization

| ID | Task | Exit criterion |
|----|------|----------------|
| P2.1 | Intervention API `do(θ)→Δy` on synth + stim | Signed prediction scores in report |
| P2.2 | Optional discrete path router (A) | Path confidences; SI unless clearly needed in main |
| P2.3 | Ban “causal attention” / unclassified discovery language | Manuscript + STATUS compliance |

---

## Phase 3 — Manuscript freeze

| ID | Task | Exit criterion |
|----|------|----------------|
| P3.1 | Fill `scripts/sn-article-nmi.tex` numbers | Curves, invertibility, Domain II, form/IC/gate |
| P3.2 | Methods: derivation + I/II/III | Reviewer triple answered in text |
| P3.3 | Demote leftovers that fail gate | SoCal/AHEPA/weak EEG not main claims |

---

## What will *not* be done

- Revive SoCal-unique / AHEPA as pillars
- Token-level “causal attention”
- Call residuals discoveries before gate-(c)
- Shrink dual-domain thesis for convenience

---

## Dependency graph

```
P0.1 LC ──────────────┐
P0.2 DANDI ───────────┼─→ P3 manuscript numbers
P0.3 invertibility ───┘
         │
         ├─→ P1.1 form sweep ─→ P1.3 residual gate ─→ P3 discovery language
         └─→ P1.2 |θ| select ─┘
P2.1 intervention ∥ with P1 (can start after P0.3)
P2.2 path router optional after P1
```

---

## Cadence

1. While LC runs: CPU can start **P1.1 scaffold** (synth form neighbors) without GPU contention if careful.
2. After LC: aggregate → Domain II GPU → finish P1 → P2 reports → P3 text.
3. Each phase writes under `outputs/nmi_track/` and updates `STATUS.md`.
