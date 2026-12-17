# Continuous dynamical space Θ(λ)

**Date:** 2026-08-22  
**Status:** **PASS** (primary wave→diffusion; `unified_theta_lambda_v1/`)  
**Code:** `theta_paths.py`, `dynamics.py`  
**Runner:** `studies/propagation_dynamics/run_unified_theta_lambda_dynamics.py`

---

## From unified representation → continuous dynamical space

Tier 1.75 showed that wave / instantaneous / (graph-)diffusion are **named corners**
of one operator \(P(X;G,\Theta)\).

The deeper claim needs a **one-parameter family**

\[
\Theta(\lambda),\qquad \lambda\in[0,1]
\]

with interpretable intermediate dynamics:

\[
\lambda=0 \;\rightarrow\; \text{wave}
\quad\longrightarrow\quad
\text{damped-wave}
\quad\longrightarrow\quad
\lambda=1 \;\rightarrow\; \text{diffusion}.
\]

---

## Telegrapher motivation

Continuum telegraph / Cattaneo equation:

\[
\partial_t^2 u + \frac{1}{\tau_{\mathrm{rel}}}\partial_t u = c^2\nabla^2 u
\]

| limit | regime |
|--|--|
| \(\tau_{\mathrm{rel}}\to\infty\) | wave |
| \(\tau_{\mathrm{rel}}\to 0\), \(D=c^2\tau_{\mathrm{rel}}\) | diffusion |
| finite \(\tau_{\mathrm{rel}}\) | damped-wave |

---

## Discrete proxy on the unified (A, τ) contract

\[
\begin{aligned}
\delta(\lambda) &= (1-\lambda)^2 && \text{(delay)}\\
\eta(\lambda) &= \lambda^2 && \text{(heat mix)}\\
\zeta(\lambda) &= 4\lambda(1-\lambda) && \text{(travel-time damping; max at }\lambda=\tfrac12\text{)}
\end{aligned}
\]

Kernel:

\[
A \leftarrow A\cdot e^{-\zeta\,\tau_{\mathrm{geo}}},\qquad
\tau = \mathrm{round}(\delta\cdot\tau_{\mathrm{geo}}).
\]

At endpoints \(\zeta=0\), so Tier-1 special cases are **not** broken.

Paths implemented:

| path | meaning |
|--|--|
| `wave_to_diffusion` | primary telegrapher proxy |
| `wave_to_instantaneous` | delay collapse only |
| `instantaneous_to_diffusion` | spatial family → heat |

---

## Observables

Along \(\lambda\): mean lag, amp step Frobenius, impulse peak time / width,
probe MSE, phase label ∈ {wave_like, damped_wave, transitional, diffusive, instantaneous_like}.

**Gate `dynamical_space_pass`:** finite + continuous-enough amp steps + monotone lag
decrease on wave→diffusion + visits wave-like and diffusive/instant ends.

**`visits_damped_wave`:** mid-path damping bump + phase label — supports intermediate
physics, not only endpoint interpolation.

---

## Run

```bash
cd /home/bob/TRELLIS/HNF
export PYTHONPATH=.
python studies/propagation_dynamics/run_unified_theta_lambda_dynamics.py \
  --n-lambda 21 --with-sst \
  --output-dir outputs/propagation_dynamics/unified_theta_lambda_v1
```
