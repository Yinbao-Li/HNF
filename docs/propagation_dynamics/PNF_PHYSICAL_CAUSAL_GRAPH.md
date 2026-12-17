# PNF as a Physical Causal Graph (locked — not “causal attention”)

**One-line:** Causal structure = known physics; edge weights = intervenable kernel θ; residuals = unknown physics; attention only selects among discrete known paths.

**Forbidden:** Token-level attention marketed as “causal”; post-hoc weight plots as causal proof; “causal attention” branding.

**Allowed proof of causality:** intervene on θ (or on a discrete path) → predict measurable change → verify on held-out / future data.

This document answers the A / B / C questions without retreating from the NMI dual-domain thesis (`docs/propagation_dynamics/NMI_DUAL_DOMAIN_ROADMAP.md`).

---

## Why PNF ≠ ordinary attention

| | Ordinary attention | PNF kernel |
|--|--------------------|------------|
| Weights | data-learned, semantic | physics-indexed (γ, ω, c, D, λₖ, …) |
| Intervention | not well-defined | change θ → recompute Green probe |
| Validation | saliency / weight size | response change + wrong-physics + held-out prediction |
| Failure mode | “looks important” | residual after fixed Green = unknown physics candidate |

Do **not** “add attention to PNF.” Invert the order: upgrade kernel θ into a **physical causal graph**, then optionally put a **discrete path router** on known edges.

---

## B — Physical causal graph (primary)

### Nodes (physics-indexed quantities)
Wave / seismic: `γ`, `ω`, `c`, `ρ(t)`, coda slope / onset sharpness / mode mass (readouts).  
Diffusion / EEG–stim: `D_∥`, `D_⊥`, `α`, state-conditioned θ.  
Memory / rheology (SI only): `λ_k`, mode masses `M_k`.

### Edges (fixed by known formulas; PNF does **not** invent the DAG)
Examples (illustrative; implement domain-specific):
- `γ → coda decay rate` (attenuation / locality)
- `c → causal support / light-cone width`
- `ω → oscillatory structure in delay density`
- `ρ(t) → secondary-source amplitude modulation`
- `λ_k ↔ M` via known scaling (e.g. tube / Prony relations where applicable)
- stim Green `(D,α) → evoked surface / depth field`

**What PNF learns:** numerical values on these edges (Softplus-constrained θ), not the edge set.

**What residuals mean:** structure left after fitting known edges. Residuals are **candidates** for unknown physics, never automatic discoveries.

### Intervention API (required for any B claim)
1. Fit θ on train.
2. Apply `do(θ_i ← θ_i + Δ)` (or clamp / replace principle = wrong-physics).
3. Forward probe → predict Δy on held-out waveforms / fields.
4. Compare predicted Δy to observed Δy (or to ground-truth synth).
5. Report: intervention effect size, not attention magnitude.

Existing scaffold to reuse: `studies/propagation_dynamics/run_nmi_synth_invertibility_suite.py` (correct vs wrong-physics on **response MSE**; multi-start). Extend that suite rather than inventing a new “attention” story.

---

## A — Path selection only (optional, discrete)

Attention is allowed **only** as a soft router over a **finite menu of known causal paths**, e.g. for coda / sparse recon:
1. VS / geometric spreading dominated
2. Scattering-Q / attenuation dominated
3. Source–path coupling dominated
4. (optional) “none of the above” → residual bin

**Output of A:** path confidence `π_path`, not token saliency.  
**High residual + low max π:** unknown mechanism flag → hand off to C protocol.  
**Not allowed:** continuous token attention as the paper’s interpretability claim.

Implementation sketch (later, after LC + Domain II numbers):
- Path heads = frozen or lightly parameterized Green variants / classical summaries.
- Router = small MLP or softmax over path logits conditioned on (ρ, θ summaries).
- Ablation: router vs single forced path vs wrong path.

---

## C — Unknown-physics protocol (the gold mine; attention cannot deliver this)

**Critical refinement:** A large residual after fitting \(K_\theta\) is **ambiguous**. It may be
noise, **Ansatz misspecification**, or true novelty. Calling every leftover “unknown
physics” is exactly the reviewer knife that sinks β_res / EEG leftover stories.

Full taxonomy + form/|\theta| closure: `docs/propagation_dynamics/PNF_PRIOR_CLOSURE.md` (Principles I–III).

A leftover is a **discovery candidate (gate class c)** only if **all** hold:

1. **Structured residual** (not white noise): coherent in time/space.
2. **Form-and-init robust:** survives multi-start **and** neighbor form sweep (I).
3. **Predictive / intervenable** on held-out / future data (signed a priori claim).

If the residual vanishes under a neighbor form → label **Ansatz mismatch**, not discovery.
If it fails prediction → not discovery.

**Hard lesson already locked:** SoCal β leftover ≈ classical coda geography (`ΔR²≈0` for PNF latents). That fails uniqueness → **not** a C claim. Do not revive it.

---

## Mapping onto NMI figures (no new venue story)

| Paper need | Causal-graph role |
|------------|-------------------|
| Domain I invertibility / wrong-physics | **B interventions** on synth + STEAD-readable θ |
| Learning curves | sample efficiency of recovering **readable edges**, not only F1 |
| Domain II stim field | intervene on stim/Green θ; predict held-out electrodes / depth |
| Facies / path menu | optional **A** path router (SI or Methods); not the headline |
| “Discovery” language | only **C**-qualified leftovers; else “readable probe” |

Manuscript primary remains `scripts/sn-article-nmi.tex`. Phrase claims as *intervenable physical probe / causal graph*, never *causal attention*.

---

## Execution order (relative to running GPU LC)

1. **Do not interrupt** learning-curve GPU jobs.
2. Extend invertibility suite → explicit **intervention report** (Δθ → Δresponse; wrong-principle).
3. Domain II: same API on stim Green (do(D), do(α), mask electrodes).
4. Only if A is needed for narrative: discrete path router on seismic coda / stim paths.
5. C claims: only after predictive holdout; SoCal-style fishing banned.

---

## Success criterion (reviewer-facing)

> Can we change a named physical parameter and correctly predict how the measurement changes—better than a black box that has no intervenable θ?

If yes, PNF’s moat is secured. Weight plots are irrelevant.
