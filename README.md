<div align="center">
<img src="assets/huygens_wavefront.gif" width="100%" alt="A wavefront bending through a slow medium, rebuilt from Huygens secondary wavelets"/>
</div>

# HNF — Huygens Neural Field: research workbench

Exploratory research code built on one idea: a **learnable, causal Huygens–Fresnel propagation kernel** as a
neural-network layer, used as a probe of how signals propagate through a medium. This repository holds the
library and every study that tested the idea outside seismic phase picking.

> The finished, peer-review-ready work (the seismic phase picker and the southern-California coda-residual
> discovery) lives in **[HuygensNet](https://github.com/Yinbao-Li/HuygensNet)**. This repository is the
> workbench, and it reports negative results as plainly as positive ones.

<div align="center">
<img src="docs/propagation_dynamics/figures/pnf/pnf_journal_fig1_principle.png" width="80%" alt="The Huygens-kernel probe: principle, latents and discovery loop"/>
<br><sub>The research pattern: a Huygens kernel layer, a probe of its learned parameters, and a test of what they say about the medium.</sub>
</div>

## Layout

```
HNF/
├── hnf/                 # the library: kernels, wave layers, pickers, datasets, augmentation (+ hnf/tests)
├── common/              # shared seismic utilities used by several studies (model loaders, STEAD evaluation, baselines)
├── studies/             # one folder per research question (code only)
│   ├── eeg/                       ├── propagation_dynamics/      ├── inversion/
│   ├── fluid_rheology/            ├── huygens_deviation/         ├── medium_probes/
│   ├── cross_domain/              ├── seismic_interpretability/  └── hdd/
├── docs/<study>/        # protocols, pre-registrations, conclusions and figures for each study
├── docs/general/        # design notes and the original experiment plan
├── assets/geo/          # fault traces and coastline used by the seismic studies
├── external_data/       # small third-party datasets (Ambon)
└── requirements.txt
```

Run every script from the repository root, e.g. `python studies/eeg/run_eeg_lemon_probe.py --help`.
Datasets, checkpoints and run outputs (`STEAD/`, `data/`, `outputs/`, `results/`, `logs/`) stay local and are not tracked.

## Studies and where they stand

| Study | Question | Outcome | Key document |
|---|---|---|---|
| `eeg` | Does a Huygens or diffusion probe read disease- or cognition-related information from scalp EEG beyond spectral power? | **Negative.** Under leave-one-subject-out the probe does not beat band-power logistic regression (3-class 0.545 vs 0.568). Group effects reduce to alpha power. The LEMON pre-registered hypotheses failed. | `docs/eeg/EEG_HUYGENS_CLINICAL_NEGATIVE.md`, `EEG_LEMON_BREAKTHROUGH.md` |
| `propagation_dynamics` | Can one kernel family identify a system's propagation regime (wave, instantaneous, diffusion)? | **Regime diagnosis replicates** on LEMON (EEG prefers instantaneous coupling; SST prefers diffusion). **Prediction does not**: a pre-registered learning-curve test failed. The physics model only ties a black box at small n and loses at larger n. | `docs/propagation_dynamics/NMI_ENVELOPE_LC_PREREG.md` |
| `huygens_deviation` | Is the deviation from an ideal Huygens kernel tied to geometry or medium? | Early positive results were overturned: weak baseline, non-causal leak. Superseded by the pre-registered test above. | `docs/huygens_deviation/` |
| `fluid_rheology` | Can a memory kernel recover viscoelastic spectra and map them to molecular-weight distribution? | **Ties** classical Prony fitting on real data and **loses** to a published neural network for MWD. Only 9 paired samples. | `docs/fluid_rheology/RHEO_NATURE_DISCOVERY.md` |
| `inversion` | Can picker latents initialize layered Vp/Vs inversion? | Incomplete. Loses to a perturbed initial model (init-win 41 %), and there is no real-data ground truth. | `docs/inversion/README_ZHIZI_INVERSION.md` |
| `medium_probes` | Can S-coda radiative transfer separate scattering from absorption, and are there natural experiments (Mars, FORGE, EGS Collab, Ridgecrest, Türkiye 2023) for it? | **Negative**, stopped by pre-registered rules. Every radiative-transfer form loses held-out to classical coda Q across about 39 k waveforms. Each natural experiment failed its feasibility gate. | `docs/medium_probes/MEDIUM_PROBE_NEGATIVE_RESULTS.md`, `GROUND_TRUTH_CANDIDATES_2026-12.md` |
| `cross_domain` | Does the same layer transfer to radar, molecules, neural recordings, robotics and foveated sensing? | **Ties or losses.** RadHAR ties a BiGRU (both near 0.98). QM9 is 22 % worse than CFConv. DANDI failed its criteria. A free kernel beats Huygens on Reassemble. | `docs/cross_domain/` |
| `seismic_interpretability` | Do picker internals encode new physical relations? | No confirmed new relation; what survives is trivial or internal to the model. | `docs/seismic_interpretability/KNOWLEDGE_MINING.md` |
| `hdd` | Can a Huygens degradation process drive local waveform diffusion around P? | Pilot only. A Gaussian ablation scores higher than the Huygens forward in every protocol. | `studies/hdd/README.md` |

## Gallery

<table>
<tr>
<td width="50%"><img src="docs/propagation_dynamics/figures/propagation_dynamics/fig1_eeg_regime_ranking.png" alt="EEG regime ranking"/><br><sub><b>Propagation regime, EEG.</b> Instantaneous coupling fits scalp EEG best (A), and the wrong geometry hurts it most (B). Replicated on LEMON.</sub></td>
<td width="50%"><img src="docs/propagation_dynamics/figures/propagation_dynamics/fig6_sst_rdg_physics.png" alt="SST diffusion"/><br><sub><b>Propagation regime, ocean surface temperature.</b> Graph diffusion with a distance-dependent gain.</sub></td>
</tr>
<tr>
<td><img src="docs/eeg/figures/eeg/aniso_diffusion_geometry.png" alt="EEG anisotropic diffusion"/><br><sub><b>EEG anisotropic diffusion.</b> Learned diffusion tensor and spatial kernel. Clinically, the probe does not beat band power.</sub></td>
<td><img src="docs/fluid_rheology/figures/rheo/rheo_journal_leeds_saos.png" alt="Rheology SAOS"/><br><sub><b>Polymer rheology.</b> Memory-kernel fits of real SAOS spectra match classical Prony fitting.</sub></td>
</tr>
<tr>
<td><img src="docs/fluid_rheology/figures/fluid/spatial3d_vortex_explain.png" alt="3D flow"/><br><sub><b>Sparse 3-D flow reconstruction.</b> Vortex velocity and vorticity from scattered sensors.</sub></td>
<td><img src="docs/medium_probes/figures/turkey2023/turkey2023_structure_residuals.png" alt="Turkey 2023"/><br><sub><b>Türkiye 2023 sequence.</b> Coda residuals against structure expectation. Public data proved insufficient for a test.</sub></td>
</tr>
<tr>
<td><img src="docs/seismic_interpretability/figures/interpret/kernel_gamma_omega_semantics.png" alt="Kernel semantics"/><br><sub><b>What the seismic kernels learned.</b> Damping and frequency per branch and layer.</sub></td>
<td><img src="docs/inversion/figures/phase_ef_overview.png" alt="Inversion"/><br><sub><b>From picks to Vp/Vs.</b> Synthetic closed loop and a pseudo-2-D real-data profile.</sub></td>
</tr>
</table>

The common lesson: **the Huygens parameterization is interpretable but seldom better than a strong conventional
baseline.** Where it helped (phase picking), the gain came mainly from the training recipe. That result is
documented in HuygensNet.

## Install

```bash
pip install -r requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
