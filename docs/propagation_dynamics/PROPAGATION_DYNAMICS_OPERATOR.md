# Propagation Dynamics Operator — research framework (upgrade)

**Status:** ACTIVE — 2026-08-21  
**Supersedes:** treating Huygens as a universal physical assumption for all domains.

---

## Core claim (reframed)

Complex spatiotemporal systems evolve by recursive **local propagation dynamics**:

\[
\text{local state/source}
\;\rightarrow\;
\text{local response}
\;\rightarrow\;
\text{neighborhood propagation}
\;\rightarrow\;
\text{new local state as secondary source}
\;\rightarrow\;
\cdots
\]

**Upgrade (2026-08-22):** the preferred mathematical object is a **unified
physical computational primitive**

\[
\hat X = P(X;\,G,\,\Theta,\,\alpha)
\]

with continuous **mechanism coordinates** \(\Theta\). Wave, instantaneous
coupling, and (graph) diffusion are **special cases / limits** of \(\Theta\),
not a mandatory discrete taxonomy and not a free multi-kernel mixture.
See `docs/propagation_dynamics/UNIFIED_PHYSICAL_COMPUTATIONAL_PRIMITIVE.md`.

**Huygens/wave**, **diffusion / graph-diffusion**, **reaction–diffusion**, and
**instantaneous network coupling** remain useful **named regime points** for
matched-budget ablation (Tier 1), distinguished by:

| knob | controls |
|--|--|
| temporal response order | wave-like vs overdamped vs memoryless |
| propagation delay | finite \(c\) lag vs lag≈0 |
| attenuation / kernel shape | geometric spreading, diffusivity \(D\), graph weights |
| spatial geometry | embedding / graph metric |
| local response \(R\) | how aggregated drive updates local state |

The model does **not** learn a black-box \(X_t\to X_{t+1}\). It builds an interpretable prior propagator \(K(\Theta^\star)\) and learns the **propagation deviation**

\[
K_{\mathrm{real}} = K(\Theta^\star) \odot \alpha
\]

where \(\Theta^\star\) is the domain’s mechanism coordinate and \(\alpha\) is
reinterpreted as a **local coordinate / structure deviation in mechanism space**
(not merely “error vs universal Huygens”). Forecast error is a **probe**; the
scientific objects are **regime coordinates** + **α / δΘ**.

Multi-primitive mixtures \(\sum_k\alpha_k K_k\) are **paused** until the unified
family is validated.

---

## What we are *not* claiming

- That every system is Huygens.  
- That EEG must be diffusion (or wave). **Data chooses the regime** under matched budgets.  
- That maximizing MSE alone is success if α / kernels cease to be interpretable.

---

## Domain priors (default recommendations)

| domain | preferred \(K_{\mathrm{prior}}\) family | why |
|--|--|--|
| Seismology (STEAD, …) | **wave / Huygens** (geometry + delay) | clear positions + travel-time structure; Phase-1 closed as weak geometry-sensitive α under this prior |
| Scalp EEG | **compare** instantaneous / graph-diffusion / wave | Phase-2 v4: **lag=0 beat delayed Huygens** → do not force delay; run fair prior ablation |

STEAD Phase-1 remains historically valid under the **narrow** closed claim (see `HUYGENS_DEVIATION_PHASE1_CONCLUSIONS.md`), but is now read as: *wave-regime prior is useful in seismology*, not *Huygens is universal*.

---

## Unified model requirements

Supported prior regimes (minimum):

1. **`wave`** — amplitude × finite geometric (or pick) lag (legacy Huygens).  
2. **`diffusion` / `graph_diffusion`** — geometry- or graph-based heat-like weights, **lag = 0** (or explicit small diffusion step, still non-wave).  
3. **`instantaneous`** — geometry-weighted coupling with **lag ≡ 0**.

Fair comparison protocol:

- same dataset splits / epochs / subjects  
- same α class (e.g. distance-structured or free edge)  
- same local-response capacity and freeze policy  
- same step budget, seeds, and nulls  

Required outputs per run:

- next-step / multi-step predictions (probe only)  
- \(K_{\mathrm{prior}}\) (amp, lag)  
- deviation field \(\alpha(x,t)\) or static \(\alpha_{ij}\)  
- regime parameters (e.g. \(c,\gamma\) or \(D,\tau\))  

Required experiments:

| experiment | purpose |
|--|--|
| prior ablation | which regime fits under matched budget |
| geometry ablation / wrong-geometry control | is structure geometry-bound |
| lag ablation | does finite delay help or hurt |
| counterfactual propagation | edit α or \(K_{\mathrm{prior}}\), compare rollout |

---

## Scientific questions

1. Do different complex systems admit an **identifiable local propagation regime** under this decomposition?  
2. Can anomalies be represented as **structural deviations** of real propagation from a chosen prior (\(α\) / \(\Delta K\))?  

---

## Code map

```
hnf/propagation_dynamics/     # unified priors + regime compare
  priors.py                   # wave | instantaneous | diffusion | graph_diffusion
  regime_invert.py            # distance-α invert under any prior
docs/propagation_dynamics/PROPAGATION_DYNAMICS_OPERATOR.md   # this file
studies/eeg/run_eeg_propagation_regime_ablation.py
```

Legacy STEAD/EEG Huygens tools under `hnf/huygens_deviation/` remain for Phase-1/2 archives; new work targets this package.

---

## Immediate experimental program (EEG)

Given v4 + regime ablation merged:

1. ~~Fair ablation~~ → **preferred regime = `instantaneous`** (then graph_diffusion; wave last).  
2. **Hardening (paper Tier-2):** `studies/eeg/run_eeg_instantaneous_harden.py` — CF wrong-geometry, α permutation, subject bootstrap.  
3. Graded claims: `docs/propagation_dynamics/PROPAGATION_DYNAMICS_PAPER_CLAIMS.md`.  
4. Seismology stays on `wave` unless a parallel regime ablation is commissioned.
