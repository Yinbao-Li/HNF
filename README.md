# HNF — Huygens Neural Field: research workbench

Exploratory research code built on one idea: a **learnable, causal Huygens–Fresnel propagation kernel** as a
neural-network layer, used as a probe of how signals propagate through a medium. This repository holds the
library and every study that tested the idea outside seismic phase picking.

> The finished, peer-review-ready work (the seismic phase picker and the southern-California coda-residual
> discovery) lives in **[HuygensNet](https://github.com/Yinbao-Li/HuygensNet)**. This repository is the
> workbench, and it reports negative results as plainly as positive ones.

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

The common lesson: **the Huygens parameterization is interpretable but seldom better than a strong conventional
baseline.** Where it helped (phase picking), the gain came mainly from the training recipe. That result is
documented in HuygensNet.

## Install

```bash
pip install -r requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
