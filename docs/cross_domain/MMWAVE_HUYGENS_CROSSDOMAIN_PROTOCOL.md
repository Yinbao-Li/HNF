# mmWave Huygens cross-domain validation (STEAD ↔ RadHAR)

**Goal:** Validate STEAD seismology wave-regime conclusions on an independent
**public** FMCW mmWave domain — not synthetic data.

**Dataset:** [RadHAR](https://github.com/nesl/RadHAR) (Singh et al., ACM mmNets 2019).
TI IWR1443BOOST, 77–81 GHz, ~30 Hz, human activity point clouds with per-point
``range``, ``doppler_bin``, ``velocity``, ``intensity``.

We aggregate points into **range-bin × slow-time** envelopes (propagation axis),
then run the same matched-budget regime ablation used for STEAD.

## STEAD ↔ RadHAR mapping

| Seismic (STEAD) | RadHAR mmWave |
|---|---|
| Multi-station envelope graph | Range-bin slow-time graph (1-D axis) |
| Inter-station delay | Round-trip delay τ = 2R/c per bin |
| Wave regime prior | EM multipath / finite propagation lag |
| Event windows | Activity recording segments (2 s windows) |
| Catalog geometry | Range-bin centre distances (m) |

Point-cloud (x,y,z) coordinates are **not** the PNF input — they are aggregated
to range–time, preserving propagation along the radial axis.

## Workflow

```bash
# 1. Download public RadHAR recordings (GitHub)
python studies/cross_domain/download_radhar.py

# 2. Cross-domain validation (requires data/radhar/Data/*.txt)
python studies/cross_domain/run_mmwave_huygens_crossdomain.py --device cuda
```

Outputs: `outputs/mmwave/radhar_crossdomain_v1/{SUMMARY.json,REPORT.md}`

## Gates (pre-registered)

| Gate | Test | Pass |
|---|---|---|
| **G1** | Regime ablation on RadHAR windows | `preferred == wave` |
| **G2** | Leave-one-activity-out: wave MSE < instantaneous MSE | win rate ≥ 60% |
| **G3** | RadHAR preferred == STEAD preferred | both `wave` |

## Paper sentence (if G1+G3 pass)

*On public RadHAR FMCW recordings, matched-budget regime ablation selects the
same delayed wave prior as STEAD seismology — an independent electromagnetic
cross-domain replication of finite-lag propagation.*

## Files

| Path | Role |
|---|---|
| `studies/cross_domain/download_radhar.py` | Clone RadHAR `Data/` from GitHub |
| `hnf/radhar_io.py` | Parse `.txt` → range×slow-time windows |
| `studies/cross_domain/run_mmwave_huygens_crossdomain.py` | G1–G3 on real data only |

## Honesty

- RadHAR provides point clouds, not raw IQ; we use **range–time** derived from
  public fields (range, intensity) — still real sensor data, not simulation.
- Activity labels are for LOAO splits only, not classification claims.
- G2 tests regime **consistency across activities**, not HAR accuracy.

## Citation

```bibtex
@inproceedings{singh2019radhar,
  title={RadHAR: Human Activity Recognition from Point Clouds Generated through a Millimeter-wave Radar},
  author={Singh, Akash Deep and Sandha, Sandeep Singh and Garcia, Luis and Srivastava, Mani},
  booktitle={Proceedings of the 3rd ACM Workshop on Millimeter-Wave Networks and Sensing Systems},
  year={2019}
}
```
