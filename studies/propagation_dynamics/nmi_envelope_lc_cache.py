#!/usr/bin/env python3
"""Cache STEAD multi-station envelope events (5-10 stations, 100 bins over 50 s from origin) for the envelope
learning-curve test. train: first 1024 (dataset shuffle seed 42), val: 256, test: 256. Padded to 10 stations."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from hnf.huygens_deviation.stead_event_dataset import STEADMultiStationEventDataset as D
CAP = {"train": 1024, "val": 256, "test": 256}; NM = 10
for sp, n in CAP.items():
    D(sp, min_stations=5, max_stations=NM, seq_len=100, duration_sec=50.0, max_events=None)
    ds = D(sp, min_stations=5, max_stations=NM, seq_len=100, duration_sec=50.0, max_events=n)
    B = len(ds); T = 100
    x = np.zeros((B, NM, T), np.float32); xy = np.zeros((B, NM, 2), np.float32); dij = np.zeros((B, NM, NM), np.float32)
    dsrc = np.zeros((B, NM), np.float32); prel = np.full((B, NM), np.nan, np.float32); mask = np.zeros((B, NM), bool)
    dt = np.zeros(B, np.float32); depth = np.zeros(B, np.float32); sid = []
    for i in range(B):
        s = ds[i]; k = int(s["n_stations"])
        x[i, :k] = s["x"].numpy(); xy[i, :k] = s["xy_km"].numpy(); dij[i, :k, :k] = s["dist_ij_km"].numpy()
        dsrc[i, :k] = s["dist_src_km"].numpy(); prel[i, :k] = s["p_rel_sec"].numpy(); mask[i, :k] = True
        dt[i] = float(s["dt_sec"]); depth[i] = float(s["source_depth_km"]); sid.append(s["source_id"])
        if i % 128 == 0: print(sp, i, flush=True)
    np.savez_compressed(f"results/nmi_envelope_lc/cache_{sp}.npz", x=x, xy=xy, dist_ij=dij, dist_src=dsrc, p_rel=prel,
                        mask=mask, dt=dt, depth=depth, source_id=np.array(sid))
    print(sp, "saved", B, "events; stations/event mean", mask.sum(1).mean(), flush=True)
