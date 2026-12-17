#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build trial-level panel from DANDI:000458 NWB files.

Extracts per electrical-stimulation trial:
  - subject / session / state (awake|anesthesia|recovery)
  - stim onset, EEG snippet, electrode XYZ
  - optional LFP / spike-rate targets when present

Writes parquet/csv + meta for leave-one-animal-out splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/dandi/000458")
    p.add_argument("--output-dir", default="outputs/nmi_track/dandi458_panel")
    p.add_argument("--pre-sec", type=float, default=0.05)
    p.add_argument("--post-sec", type=float, default=0.5)
    p.add_argument("--max-trials-per-file", type=int, default=80)
    return p.parse_args()


def _state_from_epochs(t0: float, epochs: list[tuple[str, float, float]]) -> str:
    for name, a, b in epochs:
        if a <= t0 <= b:
            return name
    return "unknown"


def process_nwb(path: Path, args: argparse.Namespace) -> tuple[list[dict], dict]:
    from pynwb import NWBHDF5IO

    rows = []
    meta = {"file": str(path), "ok": False}
    try:
        io = NWBHDF5IO(str(path), "r", load_namespaces=True)
        nwb = io.read()
    except Exception as exc:  # noqa: BLE001
        meta["error"] = str(exc)
        return rows, meta

    subject = getattr(getattr(nwb, "subject", None), "subject_id", None) or path.stem
    # EEG electrical series — try common names
    eeg = None
    eeg_name = None
    if hasattr(nwb, "acquisition") and nwb.acquisition is not None:
        for k, v in nwb.acquisition.items():
            kn = k.lower()
            if "eeg" in kn or (hasattr(v, "data") and "ElectricalSeries" in type(v).__name__):
                # prefer explicit eeg
                if eeg is None or "eeg" in kn:
                    eeg = v
                    eeg_name = k
                    if "eeg" in kn:
                        break
    if eeg is None:
        meta["error"] = "no EEG ElectricalSeries"
        io.close()
        return rows, meta

    rate = float(getattr(eeg, "rate", None) or getattr(eeg, "sampling_rate", 500.0) or 500.0)
    data = np.asarray(eeg.data)
    # (T,C) or (C,T)
    if data.ndim != 2:
        meta["error"] = f"EEG ndim={data.ndim}"
        io.close()
        return rows, meta
    if data.shape[0] < data.shape[1]:
        # likely (C,T)
        data = data.T
    T, C = data.shape
    # electrodes
    xyz = np.zeros((C, 3), dtype=np.float64)
    try:
        et = eeg.electrodes
        if et is not None:
            tab = et.table
            idx = np.asarray(et.data).astype(int).reshape(-1)
            for j, ii in enumerate(idx[:C]):
                row = tab[int(ii)]
                # row may be dict-like
                for ax, key in enumerate(("x", "y", "z")):
                    try:
                        xyz[j, ax] = float(row[key] if isinstance(row, dict) else getattr(row, key, row[key]))
                    except Exception:
                        try:
                            xyz[j, ax] = float(tab[key][int(ii)])
                        except Exception:
                            pass
    except Exception:
        # unit grid fallback
        xyz[:, 0] = np.linspace(-1, 1, C)

    # epochs for states
    epochs = []
    try:
        if nwb.epochs is not None:
            etab = nwb.epochs
            starts = np.asarray(etab.start_time[:], float)
            stops = np.asarray(etab.stop_time[:], float)
            tags = None
            for col in ("tags", "label", "condition", "state"):
                if hasattr(etab, col):
                    tags = list(getattr(etab, col)[:])
                    break
            if tags is None and "tags" in etab.colnames:
                tags = list(etab["tags"][:])
            for i, (a, b) in enumerate(zip(starts, stops)):
                lab = str(tags[i]) if tags is not None else "epoch"
                lab_l = lab.lower()
                if "anes" in lab_l or "iso" in lab_l:
                    name = "anesthesia"
                elif "recov" in lab_l:
                    name = "recovery"
                elif "awake" in lab_l or "wake" in lab_l:
                    name = "awake"
                else:
                    name = lab_l[:32] or "epoch"
                epochs.append((name, float(a), float(b)))
    except Exception:
        pass

    # stimulus trials — prefer trials table with behavioral_epoch
    trial_rows = []
    try:
        trials = nwb.trials
        if trials is not None:
            st = np.asarray(trials["start_time"][:], float)
            n_tr = len(st)
            types = (
                [str(x).lower() for x in trials["stimulus_type"][:]]
                if "stimulus_type" in trials.colnames
                else ["electrical"] * n_tr
            )
            epochs_beh = (
                [str(x).lower() for x in trials["behavioral_epoch"][:]]
                if "behavioral_epoch" in trials.colnames
                else ["unknown"] * n_tr
            )
            valid = (
                [bool(x) for x in trials["is_valid"][:]]
                if "is_valid" in trials.colnames
                else [True] * n_tr
            )
            for i in range(n_tr):
                if not valid[i]:
                    continue
                if "elec" not in types[i] and "current" not in types[i]:
                    continue
                beh = epochs_beh[i]
                if "anes" in beh or "iso" in beh:
                    state = "anesthesia"
                elif "recov" in beh:
                    state = "recovery"
                elif "awake" in beh or "wake" in beh:
                    state = "awake"
                else:
                    state = _state_from_epochs(float(st[i]), epochs)
                trial_rows.append((float(st[i]), state))
    except Exception as exc:  # noqa: BLE001
        meta["trial_error"] = str(exc)

    # balanced sample across states
    by_state: dict[str, list[float]] = {}
    for t0, stt in trial_rows:
        by_state.setdefault(stt, []).append(t0)
    selected: list[tuple[float, str]] = []
    states_order = [s for s in ("awake", "anesthesia", "recovery") if s in by_state] + [
        s for s in by_state if s not in {"awake", "anesthesia", "recovery"}
    ]
    if states_order:
        per = max(1, args.max_trials_per_file // max(len(states_order), 1))
        for s in states_order:
            selected.extend((t, s) for t in by_state[s][:per])
        selected = selected[: args.max_trials_per_file]
    else:
        selected = []

    pre = int(args.pre_sec * rate)
    post = int(args.post_sec * rate)
    n_keep = 0
    snippets = []
    for t0, state in selected:
        i0 = int(round(t0 * rate)) - pre
        i1 = i0 + pre + post
        if i0 < 0 or i1 > T:
            continue
        snip = data[i0:i1, :].astype(np.float32)
        snip = (snip - snip.mean(0, keepdims=True)) / (snip.std(0, keepdims=True) + 1e-6)
        rows.append(
            {
                "subject": str(subject),
                "file": path.name,
                "stim_time": float(t0),
                "state": state,
                "n_channels": int(C),
                "rate": float(rate),
                "pre_sec": float(args.pre_sec),
                "post_sec": float(args.post_sec),
                "snippet_index": len(snippets),
            }
        )
        snippets.append(snip)
        n_keep += 1

    meta.update(
        {
            "ok": True,
            "subject": str(subject),
            "eeg_name": eeg_name,
            "n_channels": int(C),
            "rate": float(rate),
            "n_trials": n_keep,
            "n_epochs": len(epochs),
            "epoch_labels": sorted({e[0] for e in epochs}),
        }
    )
    io.close()
    # save snippets beside panel later
    meta["_snippets"] = snippets
    meta["_xyz"] = xyz
    return rows, meta


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(data_dir.rglob("*.nwb"))
    if not files:
        # also search nested dandiset folders
        files = sorted(data_dir.glob("**/*.nwb"))
    print(f"[panel] found {len(files)} NWB under {data_dir}", flush=True)

    all_rows = []
    file_metas = []
    snip_dir = out / "snippets"
    snip_dir.mkdir(exist_ok=True)
    for fp in files:
        rows, meta = process_nwb(fp, args)
        snippets = meta.pop("_snippets", [])
        xyz = meta.pop("_xyz", None)
        file_metas.append({k: v for k, v in meta.items() if not k.startswith("_")})
        if not rows:
            print(f"[panel] skip {fp.name}: {meta.get('error')}", flush=True)
            continue
        subj = meta.get("subject", "unk")
        np.savez_compressed(
            snip_dir / f"{fp.stem}.npz",
            snippets=np.stack(snippets, axis=0),
            xyz=xyz if xyz is not None else np.zeros((rows[0]["n_channels"], 3)),
        )
        for r in rows:
            r["npz_file"] = f"{fp.stem}.npz"
            r["subject"] = subj
        all_rows.extend(rows)
        print(f"[panel] {fp.name}: trials={len(rows)} state={meta.get('epoch_labels')}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "trials.csv", index=False)
    subjects = sorted(df["subject"].unique()) if len(df) else []
    splits = []
    for s in subjects:
        splits.append(
            {
                "test_subject": s,
                "train_subjects": [x for x in subjects if x != s],
                "n_test_trials": int((df["subject"] == s).sum()),
                "n_train_trials": int((df["subject"] != s).sum()),
            }
        )
    summary = {
        "n_files": len(files),
        "n_trials": int(len(df)),
        "subjects": subjects,
        "states": df["state"].value_counts().to_dict() if len(df) else {},
        "loao_splits": splits,
        "files": file_metas,
        "protocol": "leave-one-animal-out (mandatory for Domain II)",
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "REPORT.md").write_text(
        "\n".join(
            [
                "# DANDI:000458 trial panel",
                "",
                f"- files: {len(files)}",
                f"- trials: {len(df)}",
                f"- subjects: {subjects}",
                f"- states: {summary['states']}",
                "",
                "LOAO splits ready for sparse reconstruction experiments.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: summary[k] for k in ("n_files", "n_trials", "subjects", "states")}, indent=2))
    print(f"[panel] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
