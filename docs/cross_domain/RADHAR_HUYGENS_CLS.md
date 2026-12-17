# RadHAR: fixed Huygens/wave activity detection (task C)

**Dataset:** [RadHAR](https://github.com/nesl/RadHAR) (public TI FMCW point clouds).  
**Task:** 5-class activity detection / classification using **official Train/Test labels**.  
**Method:** STEAD-style Huygens/wave frontend (detection path), **no regime ablation**.

## Why this task

RadHAR only provides activity class labels. Empty-scene / onset labels are absent,
so event-presence and onset detection are not supported. Class-conditional
detection (C) is the only supervised task the public release supports.

## Mapping from STEAD

| STEAD | RadHAR |
|---|---|
| Multi-component trace | Range-bin envelope `(C, T)` |
| Wave / Huygens encoder | `RadHARHuygensClsModel` (fixed `principle=huygens`) |
| Detection head | Softmax over 5 activities |
| EQ / noise labels | Official activity folders |

## Run

```bash
python studies/cross_domain/download_radhar.py
python studies/cross_domain/train_radhar_huygens_cls.py --device cuda
```

Windows follow the paper’s temporal scale: **2 s (60 frames @ 30 Hz)**, stride **10 frames**.
Input is **range×slow-time** from public fields (`range`, `intensity`), not the
official 10×32×32 voxels — so accuracy is not directly comparable to the paper’s
92% TD-CNN+LSTM number.

## v2 (rich features)

```bash
python studies/cross_domain/train_radhar_huygens_cls_v2.py --device cuda
```

Adds range–Doppler + velocity + bearing cues, disk cache, augment, class weights.
Output: `outputs/mmwave/radhar_huygens_cls_v2/`
