# CHANGELOG

## 2026-11-16 — Phase 0 audit (no manuscript edits)

- **Added** `AUDIT.md`: code–manuscript discrepancy audit (run28 vs c2f/v14), claim–evidence matrix for Abstract/Intro/Conclusion, TGRS compliance preview, and Phase 1–2 blockers.
- **Reason:** User-requested Phase 0 deliverable before any manuscript changes; establish evidence-backed GO/NO-GO baseline for TGRS preparation.
- **Not changed:** `paper/tgrs/main.tex`, run28 code path, checkpoints, or experiment outputs.

## 2026-11-16 — Audit correction: PickBlue / DiTingMotion baselines

- **Updated** `AUDIT.md` with CORRECTION section and revised Phase 2 item 3.
- **Reason:** User correction — (1) PickBlue cannot be used as STEAD→OBS cross-domain baseline without deployment/event-overlap analysis and 3C vs 4C disclosure; at best an in-distribution OBS reference. (2) DiTingMotion has no SeisBench picking weights and is a polarity classifier, not a picker; must verify weight source or replace, not skip.
- **Verified:** SeisBench 0.4.1 `PickBlue()` → 4C `Z12H` `from_pretrained("obs")`; paper OBS eval is 3C `21Z` on same corpus test split; `DiTingMotion` absent from SeisBench; Zhao 2023 task = FMP polarity.
- **Not changed:** manuscript, code, or experiment outputs.

## 2026-11-16 — Phase 1 packaging (in progress)

- **Added** `LICENSE` (MIT), pinned `requirements.txt`, `REPRODUCE.md`, `configs/tgrs_v14/*`, `tools/reproduce_table_compute.py`, `paper/tgrs/expected/compute.{json,tex}`.
- **Reason:** Approved Phase 1 reproducibility package for TGRS v14 (c2f); checkpoint stays on Release, not git.
- **AUDIT:** appended ERRATA (obliquity ablation; non-physical vP/vS) and Phase 2 GPU-hour cost table (no training launched).

## 2026-11-16 — Phase 1 commit ready; push needs your GitHub token

- **Local commit:** `80a3041` — c2f code, configs, LICENSE, pinned requirements, REPRODUCE.md, README paper-model box.
- **Local tag:** `tgrs-v14` → same commit.
- **Reproduce smoke (local):** Table V Params → `600916` / `0.601` OK.
- **Push blocked in agent environment** (HTTPS auth). Run the commands in the Phase 1 report.

## 2026-11-16 — Phase 1 GPU smoke (Table V)

- Re-ran `reproduce_table_compute.py` on CUDA and `paper_compute_bench.py` → `outputs/paper_tgrs/compute_rerun_2026-11-16.json`.
- Params/MiB match expected; throughput ~9% below frozen paper numbers on same 3080 Ti (not used to edit manuscript).

## 2026-11-16 — tgrs-v14 Release checkpoint upload BLOCKED (auth)

- Local `outputs/stead_c2f_imp_RSP/last.pt` SHA256 verified OK:
  `b79743f8fbd524f25a763c30137de8b873585e6851bfb1d64edc912e9c0a60b1` (matches REPRODUCE.md).
- `gh` installed to `~/.local/bin/gh` (v2.62.0) but **not logged in** (`gh auth status`: not logged into any GitHub hosts).
- **Did not upload**; did not put checkpoint into git. Manual upload required by owner.

## 2026-11-16 — tgrs-v14 Release checkpoint upload COMPLETE

- Created GitHub Release on existing tag `tgrs-v14` (tag was present; prior “release page” had no Release/assets — API listed 0 releases).
- Asset: `stead_c2f_imp_RSP_last.pt` (7.1 MiB / 7411145 bytes).
- SHA256 (local + `gh release download` + public curl): `b79743f8fbd524f25a763c30137de8b873585e6851bfb1d64edc912e9c0a60b1`.
- Public URL verified: https://github.com/Yinbao-Li/HNF/releases/download/tgrs-v14/stead_c2f_imp_RSP_last.pt
- Note: first minutes after upload returned public 404 (CDN); later closed-loop OK. Wrong temporary asset name `last.pt` was removed.

## 2026-11-16 — Store agreed TGRS target spec

- Added `docs/TGRS_TARGET_SPEC.md` verbatim (agreed framing 2026-11-16); no edits to the text.
- Reason: Phase 2 spending gate — every subsequent item must serve a line in this spec.

## 2026-11-16 — Phase 2.7 AE cluster-bootstrap CIs

- Added `tools/phase2_cluster_bootstrap_ci.py`, results under `results/phase2/2_7_ci/`.
- Event/sensor/trace F1 CIs (n_boot=1000) + event AP (n_boot=200) on AE zs_seeds.
- Finding: Minusil tol50 ΔF1 ours−pn_aug CI excludes 0 **against** ours; AP still favors ours. Headline dumps pending GPU dump.

## 2026-11-16 — Phase 2.5 controlled compute re-bench

- `tools/phase2_controlled_compute_bench.py` → `results/phase2/2_5_compute/`.
- Protocol: idle GPU, batch=64, warmup=20, ≥5 runs median; continuous throughput for bf16.
- Diff vs manuscript Table V: throughput −8.7% to −12.5%; MiB essentially unchanged. Did not edit main.tex.

## 2026-11-16 — Phase 2.3 Path B PickBlue 4C OBS ID reference

- `tools/phase2_pickblue_obs_id_ref.py` → `results/phase2/2_3b_pickblue_obs/`.
- Separate table only; 4C Z12H; disclosures recorded. Not merged into STEAD→OBS transfer.

## 2026-11-16 — Phase 2.3 Path A SeisT verification (STOP)

- `results/phase2/2_3a_seist_verify/VERIFICATION.md`: URL/license/size/ETag OK; weights DiTing-trained → STEAD-only protocol FAIL as published. Download/adapter/eval deferred pending user choice (zero-shot DiTing / retrain STEAD / Path C).

## 2026-11-16 — Phase 2.6 decision

- ρ-scrub / waveform-edit scale-up: **rejected**. Not manuscript claims; keep as supplement case studies or drop. No new runs.

## 2026-11-16 — Phase 2.7 headline dumps + CI; Path A→C

- Dumped STEAD/ETHZ/OBS hit arrays; recomputed cluster CIs.
- SeisT Path A FAIL (DiTing weights) → Path C claim-downgrade note; no download/eval.
- STEAD dump P@0.5 CI excludes manuscript 0.988; ETHZ/OBS dump abs F1 ≪ paper eval — report only.


## 2026-11-16 — 2.2 revised: stop 182-ep; align at 20 ep

- User stopped matched-budget extension to 182. Comparison baseline stays EQT-aug/PN-aug at **20 ep** (already on disk).
- Partial `results/phase2/2_2_matched_budget/eqt` run discarded for claims.

## 2026-11-17 — Phase 2.1 complete; Phase 2 closed

- Pair Huygens vs free × seeds 42/43/44 finished; ETHZ/OBS eval + mean±std in `results/phase2/2_1_pair_seeds/`.
- Finding: at 20 ep, free ≈/slightly above Huygens on F1 — scope kernel claims away from accuracy win.
- Wrote `results/phase2/PHASE2_SUMMARY.md`. No Phase 3; no main.tex edits.


## 2026-11-17 — Phase A: correct 2.7 dump decoder; recompute CIs

- Root cause: ETHZ/OBS dump skipped demean/std normalize; dump F1 counted wrong-picks as FP+FN.
- Fixed `phase2_dump_headline_hits.py` to `run_c2f` + metrics_at counts; STEAD now matches manuscript 0.988.
- Recomputed headline+AE CIs; Minusil tol50 reverse still stands. Details: `results/phase2/2_7_ci/CORRECTION.md`.

## 2026-11-17 — Phase B / 2.4 low-SNR: 未修复 + Prop1 rollback

- Cond1: −5 dB P misses proposal-dominated (`results/phase2/2_4_low_snr/diagnosis_*.json`).
- Pre-registered MAD-normalized proposal + proposal-head-only FT; −5 dB P F1 Δ=+0.016 (&lt;+0.05 → 未修复).
- Prop1: ethz_dev created=1 → rolled back SNR-aware code; shipping ckpt remains `imp_RSP`.
- Deliverable: `results/phase2/2_4_low_snr/{RESULTS,CONCLUSION}.json|md`. No main.tex; Phase C not started.

## 2026-11-17 — Residual knowledge probe (unnamed information scale)

- Probe on frozen `imp_RSP`: refine residual improves timing vs physics-only (STEAD/ETHZ P frac improved 96.5%/93.2%).
- Supports exploratory claim of unnamed irreducible residual information; rejects named-new-physics wording.
- Artifacts: `results/phase2/2_4_residual_knowledge/`, `tools/phase2_probe_refine_residual_knowledge.py`. No main.tex.

## 2026-11-18 — Residual meta-filter (Branch A/B)

- Small MLP maps (SNR, distance, P–S, depth) → (|ref|, refine shift).
- Meta filters **amplitude** (STEAD R²≈0.24) but not timing shift (R²≈0); leftover≈full shift.
- Conclusion: no clean filterable physical law behind corrective residual. `results/phase2/2_4_residual_filter/`.

## 2026-11-18 — Input filter → frozen c2f (design + pilot)

- Design: residual Conv front-end \(x'=x+\alpha\mathrm{CNN}(x)\), picker frozen; see `results/phase2/2_4_input_filter/DESIGN.md`.
- Pilot 3 ep: −5 dB P F1 Δ≈+0.01 vs imp_RSP; clean Δ≈0. Not a Phase-B success. `tools/train_c2f_input_filter.py`.

## 2026-11-18 — New paper (HDD): Huygens physical-degradation diffusion

- **Not TGRS.** Minimal trainable stack: `hnf/huygens_degradation.py`, `tools/train_huygens_degradation_diffusion.py`.
- Forward \(h_t=\mathcal{H}(h_{t-1})+\sigma_t\varepsilon\); reverse → \(\hat x_0\). Smoke under `results/hdd/smoke/`.

## 2026-11-18 — HDD pilot v1 (local only): Huygens vs Gaussian

- Matched 12 ep × 20k: Gaussian lower recon MSE; Huygens heuristic denoise hurts pick F1.
- Artifacts: `tools/eval_hdd_pilot.py`, `scripts/hdd_pilot_compare.sh`, `results/hdd/pilot_v1/`. No push required.

