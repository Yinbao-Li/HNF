# Closing the prior: form, count, and new-physics gate (locked)

**Core question (one):** Is PNF’s hard physical prior both power *and* blind spot?  
**Answer:** Yes. Power = readable, intervenable θ. Blind spot = hard-coded Ansatz + ad-hoc dimension + inability to tell “new physics” from “wrong Ansatz.”

This is **methodological closure**, not engineering polish. Without the three pieces below, discovery/residual claims (β_res, EEG leftover, …) cannot survive NMI/NCS review.

Related: `docs/propagation_dynamics/PNF_PHYSICAL_CAUSAL_GRAPH.md` (A/B/C graph).  
Roadmap: `docs/propagation_dynamics/NMI_DUAL_DOMAIN_ROADMAP.md`.

---

## Reviewer triple (must answer in Methods + Fig/SI)

| # | Attack | Failure mode if unanswered |
|---|--------|----------------------------|
| 1 | Why *this* \(K(t-\tau)\), not a neighbor? | Form prior arbitrariness |
| 2 | Why \(d=|\theta|\) (γ,ω,c / K=8 / D)? | Complexity selection opacity |
| 3 | Does hard \(K\) block new physics? | Cannot separate true residual vs Ansatz misspecification |

Honest status of past leftovers: so-called “physics residuals” were **not classified**. They mixed (a) noise, (b) Ansatz misfit, (c) candidate novelty. That is why SoCal uniqueness failed and AHEPA/EEG leftovers cannot be main claims.

---

## Principle I — Form: derive *or* falsify (never “looks nice”)

### Required narrative (every domain)
1. **Derivation anchor:** Kernel family comes from a named Green / constitutive solution of the field’s linear control law, with citations:
   - Wave: Huygens–Fresnel / retarded Green under linear wave assumptions
   - EEG–stim: diffusion / damped-wave Green under continuum approx.
   - Rheology (SI): Maxwell / Prony memory under linear viscoelasticity
2. **Explicit adjacent alternatives:** State what is *not* claimed (e.g. nonlinear wave, fractional diffusion, power-law coda) and why the working Ansatz is the default under the paper’s regime.
3. **Form robustness sweep (strongly recommended for main/SI):** Refit with neighbor envelopes and report whether **scientific conclusions** (recoverable θ direction, intervention predictions, downstream readouts) are stable.

### Neighbor menu (minimum sweep)
| Default | Adjacent forms to sweep |
|---------|-------------------------|
| \(e^{-\gamma r^2}\) | \(e^{-\gamma r}\), \(e^{-\gamma r^p}\) for \(p\in\{1,1.5,2\}\), mild power-law tail \(r^{-\alpha}\) × envelope |
| \(e^{i\omega r}/(r+\varepsilon)\) | real cos carrier; \(1/(r^2+\varepsilon)\); drop obliquity χ |
| Diffusion heat kernel | isotropic κ vs anisotropic D; optional rhythm phase on/off |
| Wrong *principle* | already in invertibility (wave GT × diffusion fit) — **necessary but not sufficient** for form robustness |

**Pass criterion:** Estimated readable θ (up to reparameterization) and signed intervention effects remain consistent across neighbors; or, if they flip, **report the sensitivity** and demote discovery language.

**Existing piece:** `studies/propagation_dynamics/run_nmi_synth_invertibility_suite.py` = principle-level wrong physics.  
**Missing piece:** same-family **envelope/carrier neighbors** (form sweep). Entry to add: `studies/propagation_dynamics/run_nmi_form_robustness_sweep.py`.

---

## Principle II — Count: identifiability + information criterion

\(|\theta|\) is chosen at the **knee** where adding parameters does not change scientific conclusions and removing them loses independent readable information.

### Operational criteria (all three)
1. **Identifiability:** After fit, CI / multi-start / bootstrap / Laplace or profile likelihood on each θ must not span orders of magnitude. Unidentifiable θ → drop or reparameterize (e.g. absorb into γ–c collinearity).
2. **Model selection:** AIC / BIC / held-out LOO (or nested CV) over discrete complexity:
   - Rheology: select \(K\) (# Prony modes), do not freeze \(K=8\) by fiat
   - Wave: nested \( \{\gamma\}, \{\gamma,\omega\}, \{\gamma,\omega,c\}, \{\gamma,\omega,c,+\text{obliquity}\} \)
   - Stim: diffusion-only vs damped-wave vs hybrid (π free or fixed)
3. **True-physics count rule:** Each retained θ must carry an **independent, named semantic** *and* be statistically separable from the others (correlation / VIF / profile ridges). Collinear pairs = overcount.

**Pass criterion:** Selected model wins IC *or* matches IC-best on scientific conclusions; report parameter CVs from multi-start (already partially in invertibility suite).

**Missing piece:** `studies/propagation_dynamics/run_nmi_theta_model_selection.py` (nested θ sets + AIC/BIC/holdout + collinearity report). Rheology K must go through this before any SI claim about mode count.

---

## Principle III — Residual classifier gate (the moat)

Hard \(K_\theta\) **will** miss mechanisms outside its family. That is not a bug to hide; it is the failure mode to **detect and declare**.

### Pipeline
```
fit K_θ*  →  r = u − K_θ*[s]  →  residual gate G(r)
G ∈ {noise, mild Ansatz mismatch, systematic novelty candidate}
```

Only class **(c)** may be called “known physics cannot explain this.”

### (c) requires all three (stricter than “large residual”)
1. **Structured residual:** temporally / spatially coherent pattern (not white); e.g. systematic coda shape, electrode-layout-consistent field leftover.
2. **Form-and-init robust:** identifiable part of \(r\) survives multi-start **and** Principle-I neighbor sweep (same structure under adjacent \(K\)).
3. **Predictive / intervenable:** a priori signed claim about \(r\) (or a new effective edge) holds on held-out / future data, or responds to a control as the proposed mechanism predicts.

If (c) fails → label as **Ansatz misspecification or noise**, not discovery.  
If (c) holds → **alarm: physics outside the working Green family** — that declaration *is* the product.

This converts reviewer knife #3 into the selling point: **PNF refuses to pretend it explained what it did not, and can flag “I don’t know this physics.”**

### Mapping to prior leftovers
| Past object | Gate verdict (locked honesty) |
|-------------|-------------------------------|
| SoCal β_res | Not (c): classical coda ceiling, ΔR²≈0 |
| AHEPA leftover–MMSE | Not main (c); underpowered / exploratory |
| EEG leftover | Needs gate; primary Spearman already weak |
| Synth wrong-principle high MSE | Supports **detectable misspecification** (b/c boundary), not novelty |

**Missing piece:** `studies/propagation_dynamics/run_nmi_residual_gate.py` + Methods subsection “Residual taxonomy.”

---

## What this does *not* claim

- Soft PINN-style “physics as optional penalty” is not the fix (that reopens unreadability).
- Unconstrained token attention is not the residual gate.
- Form sweep proving total invariance is unlikely; **reporting sensitivity** is acceptable; **hiding it** is not.
- The gate does not invent new Green forms automatically; it **classifies** and **escalates** to human/theory for a new family.

---

## Paper placement (NMI draft)

Primary draft: `scripts/sn-article-nmi.tex`.

| Principle | Where |
|-----------|--------|
| I derivation + neighbor table | Methods (kernel); SI form-robustness figure |
| II IC / identifiability | Methods (θ selection); SI nested models |
| III residual gate | Methods + short Results “when the probe refuses” |
| Language ban | Do not call unclassified leftovers “discoveries” |

One sentence for abstract/discussion:

> Hard Green priors buy intervenable θ at the cost of Ansatz risk; we close that risk with form robustness, identifiability-based dimension, and a residual gate that separates noise, misspecification, and novelty candidates.

---

## Execution order (do not interrupt GPU learning curves)

1. Learning curves finish + aggregate.
2. **Form robustness sweep** (extend invertibility neighbors).
3. **θ model selection** report (wave nested + rheology K + stim principle).
4. **Residual gate** v0 on synth (known misspecification vs noise) then Domains I/II leftovers.
5. Only then upgrade discovery wording in `sn-article-nmi.tex`.

## Success criterion (reviewer-facing)

> If the true mechanism leaves the Green family, do we **detect and declare** misspecification/novelty rather than silently absorb it into γ/ω/c and call the leftover “discovery”?
