# Türkiye 2023 — hardening protocol (no compromises)

**Status:** KO-only public FDSN board is **insufficient** for discovery-grade same-station cells.  
**Non-negotiables (locked with SoCal / Cascadia):**

1. Facies ceilings frozen (peak 1.0; coda −0.198/−0.113; onset 0.877/0.733) — **never retuned on Türkiye maps**
2. Same-station design
3. Discovery bar: **≥8 stations** and Mann–Whitney \(p<0.05\)
4. No painting of Anatolian “Salton geography”
5. Independence: classical \(q_c\) always; \(V_S\)/\(Q\) only if a published regional cube exists (else state unavailable)

## Why the current board fails (geometry, not method)

| Fact | Number |
|------|--------|
| Valid KO traces | 2126 @ 18 sites |
| 0.25° / 0.5° cell same-station pairing | 1–3 sites |
| Pre-registered fault-corridor arms (≥8 traces/arm) | ≤4 sites |
| Lon/lat province splits with ≥8/arm | 0 sites |

Aftershocks cluster on the EAF; each 0.25° midpoint cell is dominated by rays to **one** nearby KO station. Lowering the station bar, merging cells post hoc, or retuning ceilings would be a compromise. We refuse that.

## What solid experiment closes the gap

### Primary (required): AFAD TK strong-motion aftershock panel

Turkish National Strong Motion Network (`TK`, DOI 10.7914/SN/TK) has **hundreds** of stations in the meizoseismal area. Event-triggered records are published on **TADAS** (`https://tadas.afad.gov.tr`); continuous raw data via **TDVMS** (email batch). Public FDSN federators expose ≈1 TK station in-box — not enough.

**Target panel (pre-registered):**

- Events: EMSC or AFAD catalogue, \(M\ge3.5\), 2023-02-06 → 2023-05-01, same geographic box
- Stations: all `TK` (HN/HG) + existing `KO` HH/BH inside box with ≥20 traces after distance gate
- Distance: **20–120 km** (unchanged)
- Window: **60 s**, 100 Hz, 3C (integrate acceleration → velocity for PNF if needed; document)
- Facies: **same frozen ceilings**
- Structure: ridge \(\lambda=8\) + GEM fault distance + station FE
- **Primary test (pre-registered before looking at TK \(\beta_{\mathrm{res}}\) maps):**

  **EAF corridor province**  
  - In: path midpoint within **15 km** of GEM East Anatolian / rupture-adjacent polylines in box  
  - Out: midpoint **≥30 km** from those polylines (0.5-cell-style buffer: exclude 15–30 km)  
  - Same-station \(\Delta\beta\); require **≥8 stations** with ≥8 traces in each arm; report site-median \(\Delta\beta\), sign fraction, Cohen \(d\), MW \(p\)

  **Secondary:** 0.25° cells only if ≥8-station pairing appears naturally; never as a fallback that softens the bar.

### Secondary densification (does not replace TK)

- Add KO `HN` channels from KOERI (already in inventory; ~8 extra SM sites)
- Longer time / slightly lower \(M\) only to thicken per-station arms — **not** to redefine facies

### Explicitly rejected “fixes”

- Drop discovery bar below 8 stations  
- Retune coda/onset/peak thresholds on Türkiye  
- Claim single-station path contrasts as Domain I replicas  
- Use mainshock-only Zenodo SAC packs as a same-station aftershock panel  
- Invent \(V_S\)/\(Q\) proxies when no cube exists  

## Data acquisition checklist (human + code)

1. TADAS: for each selected aftershock event ID, download **Raw acceleration, SAC or miniSEED, 3C** for all available TK (+ KO SM) stations  
2. Drop zips into `data/turkey2023_tadas/raw_zips/`  
3. Run `studies/medium_probes/ingest_tadas_turkey2023_panel.py` → HDF5 + panel CSV  
4. Run `studies/medium_probes/run_turkey2023_structure_pipeline.py --panel-dir ...` with **unchanged** ceilings  
5. Run `studies/medium_probes/validate_turkey2023_preregistered_provinces.py` (corridor test above)  
6. Lock numbers into `outputs/structure_residual_turkey2023_tk/DISCOVERY_DOSSIER.md`

TDVMS continuous (`tdvms_py`) is acceptable if TADAS event packs are incomplete; same frozen analysis applies.

## Decision rule for the paper

| Outcome | Paper claim |
|---------|-------------|
| Corridor test ≥8 stations, \(p<0.05\), ceilings frozen | **Positive** method transfer + Anatolian same-station closure (still not “Salton moved east”) |
| TK panel still <8 stations | State data still insufficient; do **not** claim cells |
| Significant only after retuning / lowering bar | **Do not publish** as Domain I hardening |

SoCal / Cascadia remain the discovery anchors until the top row is met.
