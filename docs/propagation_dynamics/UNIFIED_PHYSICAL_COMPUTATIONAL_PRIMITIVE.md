# Unified Physical Computational Primitive

**Date:** 2026-08-22  
**Status:** ACTIVE — special-case + continuum + real-domain empirical instances **PASS**  
**Code:** `hnf/propagation_dynamics/unified/`  
**Artifacts:** `unified_special_case_v1/`, `unified_continuum_v1/`, `unified_empirical_instances_v1/`  
**Paused:** multi-primitive linear mixture (`compositional/`) — see `COMPOSITIONAL_MECHANISMS.md`

---

## Science question

Does there exist a **single** local state-transition family

\[
\hat X = P(X;\, G,\, \Theta,\, \alpha)
\]

such that **wave**, **instantaneous coupling**, and **(graph) diffusion** are **special cases / limits** of continuous structural parameters \(\Theta\), with STEAD / EEG / SST Tier-1 results as **empirical instances** of different regime coordinates — rather than three unrelated models or a free latent mixture?

If the family cannot recover legacy operators at named corners, or continuum paths are unstable / uninterpretable: **do not claim unification**; keep discrete regime ablation.

---

## Interface (decoupled)

| piece | symbol | role |
|--|--|--|
| state | \(X\in\mathbb{R}^{N\times T}\) | local field on sensors/stations |
| geometry | \(G\) | pairwise distances, \(\mathrm{d}t\), optional mask / picks |
| mechanism coords | \(\Theta\) | continuous structural parameters (below) |
| interaction kernel | \(A_{ij}(G;\Theta)\) | spatial coupling amplitudes |
| temporal response | \(\tau_{ij}(G;\Theta)\) | integer lags |
| deviation | \(\alpha\) | local structure vs \(\Theta^\star\) (redefined) |
| local update | \(R\) | \(s\leftarrow R(s,\mathrm{agg})\) |

Aggregation (unchanged rollout contract):

\[
\mathrm{agg}_j(t)=\sum_i (\alpha\odot A)_{ij}\, X_i(t-\tau_{ij})
\]

**Extension rule:** reaction / advection / damped-wave = new terms in \(\Theta\) + kernel — **do not** fork the operator class or rewrite Tier runners.

---

## Mechanism coordinates \(\Theta\)

Primary continuous axes (regime / mechanism coordinates):

| coord | range | meaning |
|--|--|--|
| \(\delta\) `delay` | \([0,1]\) | \(0\): lag≡0; \(1\): full geometric travel-time lag |
| \(\sigma\) `spatial_mix` | \([0,1]\) | \(0\): wave/instant amp \(e^{-\gamma r^2}/(r+\varepsilon)\); \(1\): graph \(e^{-r/\ell}\) |
| \(\eta\) `heat_mix` | \([0,1]\) | blend toward continuum heat kernel |
| \(\nu\) `norm_mix` | \([0,1]\) | \(0\): column-normalize; \(1\): row-normalize (soft) |

Named Tier-1 instances:

| domain evidence | named \(\Theta^\star\) |
|--|--|
| STEAD | `wave` — \(\delta=1,\sigma=0,\nu=0\) |
| scalp EEG | `instantaneous` — \(\delta=0,\sigma=0,\nu=0\) |
| NOAA SST | `graph_diffusion` — \(\delta=0,\sigma=1,\nu=1\) (ℓ=0.05 ablation; ℓ=0.5 closure) |

---

## α (redefined)

**Legacy:** \(\alpha\) = multiplicative deviation from a *chosen discrete* \(K_{\mathrm{prior}}\) (often Huygens-shaped language).

**Unified:** given domain coordinate \(\Theta^\star\),

\[
K_{\mathrm{real}}=K(\Theta^\star)\odot\alpha
\quad\text{or}\quad
K(\Theta^\star+\delta\Theta_{\mathrm{local}})
\]

so \(\alpha\) / \(\delta\Theta\) are **local coordinates in mechanism space**, not a claim that Huygens is the universal base. Tier-2/2.5 invertors stay as-is; `alpha_coords.wrap_legacy_alpha` only re-labels vocabulary.

---

## Special-case recovery (mandatory)

| backend | role |
|--|--|
| `exact` | delegates to legacy `build_prior` — **bit-stable** for Tier 1/2/2.5 |
| `unified` | continuous family evaluated at named corners |

Runner: `studies/propagation_dynamics/run_unified_special_case_verify.py`  
Artifact: `outputs/propagation_dynamics/unified_special_case_v1/`

**Gate:** `exact_backend_recovers_legacy=YES` required. Unified corners should match; if not, publish only exact special cases + treat continuous family as exploratory.

Tier runners **unchanged** (`regime_invert`, SST/EEG ablation, RDG closure).

---

## Continuum probes

Runner: `studies/propagation_dynamics/run_unified_regime_continuum.py`  
Paths: wave↔instantaneous, wave↔graph_diffusion, instantaneous↔graph_diffusion, …  

Checks: finite amp/MSE steps along \(\Theta(u)\); lag \(\delta\) monotonic where expected; report normalize soft-blend jump ratios honestly.

---

## What we are *not* doing (for now)

- Linear mixture \(\sum_k \alpha_k K_k\) of free primitives (**paused**)
- Claiming multi-mechanism decomposition without a verified unified family
- Breaking reproducibility of existing Tier artifacts
