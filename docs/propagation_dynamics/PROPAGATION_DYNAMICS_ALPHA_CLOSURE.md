# Propagation Dynamics — α → hypothesis → reinjection (Phase B)

**Status:** ACTIVE (2026-08-22)  
**Depends on:** Phase A probes (regime identity + geometry-bound α).  
**Intent:** α carries *unknown* structure beyond \(K_{\mathrm{prior}}\). Success is not a prettier heatmap — it is **absorbing that structure into a named mechanism term** so the residual α collapses.

---

## Decomposition

\[
K_{\mathrm{real}} = K_{\mathrm{prior}}^{\mathrm{(known)}} \odot \alpha^{\mathrm{(unknown)}}
\]

| piece | role |
|--|--|
| \(K_{\mathrm{prior}}\) | Named regime (wave / instantaneous / diffusion family) |
| \(\alpha\) | Structured leftover; **candidate** for new mechanism, not the mechanism itself |
| Reinjection \(\Delta K\) or \(K'\) | Hypothesis written back into the known prior |
| Closure | After reinjection, \(\alpha \to 1\) (unknown absorbed) |

Forecast MSE remains a **probe**, not the scientific product.

---

## Protocol (fixed gates)

### B0 — Prefer regime first
Run matched-budget regime ablation. Only mine α under the **preferred** prior.

### B1 — Dictionary (α must be readable)
Represent α (or its stable part) in a **named dictionary**, not free edges:

| atom id | meaning | example |
|--|--|--|
| `rdg` | range-dependent gain \(g(r)=\mathrm{softplus}(b_0+b_1\hat r+b_2\hat r^2)\) | SST H1 |
| `az` | azimuthal anisotropy | optional later |
| `region` | partition boost (basin / landmask / hemisphere) | optional later |

**Rule:** every atom must have a one-sentence physical gloss.

### B2 — Stability mine
Across seeds / subjects (or year-blocks for SST):

- sign agreement of coefficients ≥ 0.9 (or CI excludes 0)  
- spatial pattern correlates across seeds  
- optional: azimuth / region contrasts reported (null OK)

### B3 — Hypothesis sentence
Write one falsifiable sentence, e.g.:

> Under graph-diffusion with fixed \(\ell\), multi-sensor SST needs **short–mid range boost and long-range suppression** relative to \(e^{-r/\ell}\); this is absorbed by a range-dependent gain \(g(r)\) inside \(K_{\mathrm{prior}}\).

### B4 — Reinjection
Promote the mined dictionary to a **named frozen field** \(g\) (no longer free α):

\[
K_{\mathrm{real}} = K_{\mathrm{prior}} \odot g_{\mathrm{named}}
\]

Evaluated on **held-out** windows/seeds.  
(Putting \(g\) inside a sharply localized graph-diffusion kernel before/after row-norm is a no-op when \(\ell\) is tiny — mass never sees mid/far \(r\). Prefer the α-slot freeze unless the prior support is widened deliberately.)

### B5 — Closure gates (all required for `closure_pass=YES`)

| gate | pass criterion |
|--|--|
| C1 named ≈ free | mean \((\mathrm{mse}_{named}-\mathrm{mse}_{free})/\mathrm{mse}_{free} \le 5\%\) |
| C2 named ≻ α≡1 | subject-boot CI_lo of \((\mathrm{mse}_{ones}-\mathrm{mse}_{named}) > 0\) |
| C3 geom still bound | free-α geom-null Δ CI_lo > 0 |
| C4 control | wrong dictionary (e.g. negated \(b_1,b_2\)) fails C1 (rel gap > 5%) |
| B2 stability | each mined coeff has **sign agreement** ≥ 0.9 (dominant sign; direction not pre-fixed) |

If C1–C3 pass and C4 holds → leftover was real structure, now **known**.  
If C1 fails → dictionary misspecified.  
If C4 fails (wrong also “closes”) → absorption artifact; do not claim.

### B6 — Claim language

**Allowed if `closure_pass=YES`:**  
*A stable α pattern was lifted into a named prior correction; residual α collapsed under reinjection, so that structure is explained as part of the propagation mechanism relative to the base regime.*

**Not allowed:**  
new universal law; clinical biomarker; “α itself is the discovery.”

---

## First hypothesis (SST Domain III)

**H1 — Range-dependent gain (RDG) on `graph_diffusion`**

- Mine (ablation v1): \(b_1>0\) on 100% of windows, \(b_2<0\) on 100%; near-bin \(\alpha>1\), far-bin \(\alpha<1\); azimuth ≈ isotropic.  
- Artifact: `studies/propagation_dynamics/run_sst_alpha_reinject_closure.py`
  - v1 prior-slot: **FAIL**
  - v2 named@ℓ=0.05: **FAIL** (C4)
  - v3/H1c′ named@ℓ=0.5 held-out: **`closure_pass=YES`** (`sst_alpha_rdg_closure_v3/`)
    - named ≈ free; wrong ≫ named; B2′ = sign agreement (ℓ=0.5 → \(b_1<0,b_2>0\) stable)
- Packaging: `closure_pass` in `AGGREGATE.md`.

---

## Next hypotheses (only after H1)

1. EEG instantaneous: promote stable \(b_1\) to explicit scalp range gain (same RDG atom).  
2. SST: regional atom (western boundary / tropics) if RDG leftover still structured.  
3. Residual gate taxonomy (noise / Ansatz miss / novelty) per `PNF_PRIOR_CLOSURE.md`.
