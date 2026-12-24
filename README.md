<div align="center">

<img src="docs/diagrams/banner.svg" alt="crosscam-reid — Open-set cross-camera person re-identification" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-OSNet_x1.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![React](https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)
![nginx](https://img.shields.io/badge/nginx-009639?style=for-the-badge&logo=nginx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

<br/>

[Quick Start](#quick-start) · [Architecture](#how-it-works) · [Workflow](#ml-workflow--leakage-control) · [Results](#results) · [API](#api) · [Troubleshooting](#troubleshooting)

</div>

---

Fine-tuned **OSNet x1.0** metric-learning model packaged as a single-command, CPU-only lookup product. Enrol a target with 1–5 images, query a new image from another camera, and get either the best match (plus the five closest candidates) or **`new`** when no enrolled target is close enough.

## About

- **Why open-set matters:** Nearest-neighbor lookup always returns a closest match — even for a complete stranger. In security and maritime operations, silently assigning a stranger someone else's identity is dangerous. This system balances **false accepts** against **false rejects** using a validation-calibrated cosine distance limit (`0.4340`).
- **Why Market-1501:** Public multi-camera vessel datasets are small, so training and evaluation use the standard pedestrian benchmark (**Market-1501**, 1,501 IDs, 6 cameras). The exact same metric-learning and open-set method carries over to vessels and other object domains.
- **What it is not:** Not a state-of-the-art benchmark chase, not a multi-dataset or face-recognition system, and **not yet validated on vessels or real night/IR footage**.

---

## How It Works

One `docker compose up` starts two containers bound to `127.0.0.1:8080`: an **nginx** gateway serving the React UI and enforcing upload limits, and a CPU-only **FastAPI + ONNX Runtime** service with zero PyTorch inside.

<p align="center">
  <img src="docs/diagrams/architecture.png" alt="CrossCam Re-ID system architecture and request flow" width="100%"/>
</p>

<sub>Diagram source: <a href="docs/diagrams/architecture.html">docs/diagrams/architecture.html</a> (rendered to PNG via Playwright).</sub>

| Component | Stack | Footprint & Role |
|---|---|---|
| **Gateway** | `nginx:1.27-alpine` (multi-stage) | `74.8 MB` · `~14 MiB RAM` · serves React 19 UI, refreshes all 7 SPA routes, `45 MB` limit → JSON `413` |
| **Model Service** | `python:3.11-slim` + FastAPI + ONNX Runtime | `557 MB` · `~77.6 MiB RAM` · zero PyTorch · `model.onnx` (`8.34 MB`), `~24–30 ms`/img on CPU |
| **Embedding Cache** | In-memory NumPy matrix (`store.py`) | Exact `1.0 - (mat @ q)` dot product · `192.6 ms → 9.1 ms` at 2,000 targets / 6,000 images (`21.2×` faster) |
| **Storage** | SQLite (`reid.db`) + JPEG crops (`reid_data`) | Separate 512-d float32 embedding per image, SHA-256 hashes, audit history, quality-92 RGB crops |

---

## ML Workflow & Leakage Control

Every checkpoint, hyperparameter, and threshold was selected strictly inside `bounding_box_train/` (`601` train / `150` validation IDs, seed `42`, zero overlap). Official `query/` and `bounding_box_test/` were evaluated **once** after tagging `frozen-model` (`d27eb58`).

<p align="center">
  <img src="docs/diagrams/workflow.png" alt="Leakage-free ML workflow from identity split to frozen test and post-hoc research" width="100%"/>
</p>

<sub>Diagram source: <a href="docs/diagrams/workflow.html">docs/diagrams/workflow.html</a>.</sub>

### Rules the design keeps to
- **Disjoint identities:** `splits/train_ids.txt` (601), `splits/val_ids.txt` (150), and official test (750) never overlap; `-1` junk is dropped, `2,798` `0000` distractors stay in the test gallery, and same-ID same-camera matches are removed.
- **No test tuning:** Thresholds were calibrated separately on validation only (`0.1800` baseline, `0.4340` trained at 5% FAR) before running `training/final_test.py` once (seeds `[101..105]`).
- **Exact parity:** Serving preprocessing (`inference.py`) matches evaluation exactly — PyTorch vs ONNX max absolute difference is **`1.49e-8`**.
- **Fail closed:** `GalleryStore` refuses startup and search if stored embeddings mix `model_version`s, and checks SQLite's 4-byte file change counter (offset 24) to catch external writes.
- **No dataset images in git:** Sample images in `samples/` are credited in [samples/SOURCES.md](samples/SOURCES.md).

---

## Results

**Measured on:** Windows 11 laptop — **AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM**, RTX 4060 Laptop GPU (8 GB, **training only**); Docker serving is **CPU-only**.

### Official Test Set (`query/` 3,368 vs `bounding_box_test/` 15,913 incl. 2,798 `0000`, `-1` dropped, 750 IDs, seeds `[101..105]`, `N=600` targets / `150` strangers)

| MODEL | RANK-1 | MAP | STRANGERS ACCEPTED | KNOWN REJECTED |
|---|---:|---:|---:|---:|
| Baseline, no training (`thr=0.1800`) | 14.73% | 4.46% | 10.08% ± 1.17% | 88.52% ± 0.53% |
| Your trained model (`thr=0.4340`) | 89.43% | 75.75% | 8.46% ± 1.77% | 39.15% ± 0.61% |

<sub>Wrong name at `N=600`: baseline `9.19%`, trained `2.60%`. Validation (`N=100`, 20 partitions, `thr=0.4340`): `93.73%` R1, `85.50%` mAP, `5.01%` SA, `40.57%` KR, `2.05%` WN.</sub>

### Error Trade-Off & Gallery-Size Drift

| Validation Operating Point (`osnet_x1_0_s42_ep60`) | Thr | Strangers Acc. | Known Rej. | Wrong Name |
|---|---:|---:|---:|---:|
| Strict (1% FAR) | `0.3058` | 1.01% | **82.15%** | 0.79% |
| **Chosen (5% FAR)** | **`0.4340`** | **5.01%** | **40.57%** | **2.05%** |
| Loose (10% FAR) | `0.4970` | 10.00% | 23.23% | 2.86% |

- **Why 5% FAR:** A false `"known"` silently mislabels a stranger; a false `"new"` sends a clip to a human reviewer. Tightening to 1% FAR doubles the missed-target burden (`40.57% → 82.15%`).
- **Gallery-size drift at fixed `0.4340` (official test):** Strangers accepted climbs from **`0.39%`** (`N=25`) → **`1.93%`** (`N=100`) → **`8.46%`** (`N=600`).
- **Post-hoc research (not merged into `main`):** See [docs/posthoc_open_set_study.md](docs/posthoc_open_set_study.md) and isolated branches `feat/reduce-known-rejected` and `exp/openset-phase2` (`69de9b3`) for OSNN ratio (`d1/d2 ≤ 0.80`), `N`-aware AS-norm (`17.89% → 4.23%` SA at `N=600`), Weibull EVM tail sensitivity, and darkened/low-res proxy tests.

### One Design Decision & What It Cost
Store one L2-normalized 512-d embedding per enrolled image in SQLite (no averaging) and score queries by the **minimum cosine distance** across each target's images. That preserves distinct camera viewpoints and matches calibration exactly — but storage/lookup scale linearly per image, one bad image can attract false matches, and KR is higher than prototype/score-normalization rules.

---

## Quick Start

```bash
git clone https://github.com/Adxrsh-17/crosscam-reid.git
cd crosscam-reid
docker compose up --build -d --wait
```

Open **http://127.0.0.1:8080**. Enrolled targets persist on the named Docker volume `reid_data` across `docker compose down` / `up -d` (omit `-v` to keep them).

### API
Minimal example (use `curl.exe` on Windows PowerShell 5.1):

```bash
curl -X POST http://127.0.0.1:8080/identify -F "image=@samples/laptop_query_rear.jpg"
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Model version, distance limit, enrolled target count |
| `POST /targets` | Atomic enrol (`name` + 1–5 `images`); `409` JSON on duplicate name |
| `POST /identify` | Returns `decision` (`known`/`new`), `distance`, `threshold`, and `top_matches` (up to 5) |
| `GET /targets`, `/{id}`, `/check` | List gallery, inspect history/SHA-256 hashes, check existing names |
| `POST` / `PUT /targets/{id}/images` | Append images (partial success, dup detection) or atomic replace |
| `PATCH` / `DELETE` | Rename target, delete single image, or delete identity |

---

## What Still Fails & Next Steps for Vessels

- **Five wrong matches (official test, seed 101; captions in [training/logs/five_wrong_matches_captions.md](training/logs/five_wrong_matches_captions.md); images shown in video only):**
  - 2 outfit/accessory lookalikes (`1074→1247` `0.2517`, `0878→0531` `0.2521`).
  - 1 lookalike + head-cropped true box (`1013→1199` `0.2541`, true `0.4321`).
  - **2 confirmed Market-1501 mislabels** (`0538` true `1.1259`, `1174` true `1.0416` — 19/21 crops match one person, 2/21 `c5` crops are a different person).
- **Known limits:** fixed threshold drifts with `N`; linear RAM scan (IVF-PQ only needed at million-scale); `store.py` rounds to 6 decimals before `<=`; no total image cap per target; original uploads are re-encoded to quality-92 JPEGs.
- **First changes for vessels & night:** wider input aspect ratio for hulls, paired day/night/IR data + Instance Normalization (`OSNet-IBN`/`AIN`), `N`-aware threshold calibration on a larger validation set, and operator-confirmed anchor updates (never auto-enrolling hits).

---

## Troubleshooting

| Symptom | Likely Cause & Fix |
|---|---|
| `bind: address already in use` on `8080` | Stop the process or existing Compose stack holding `8080`. |
| PowerShell `curl` complains about `-F` | Use `curl.exe` instead of bare `curl` (PowerShell aliases `curl` to `Invoke-WebRequest`). |
| HTTP `400` / `413` JSON error | Bad/corrupt file, `0` or `>5` images, `>8 MB` per file (API `400`), or `>45 MB` request body (nginx `413`). |
| `ModelVersionMismatchError` | Stored DB embeddings came from a different `model_version`; re-embed or start with a fresh volume. |

---

## Credits, Licences & AI Use

- **OSNet architecture:** unmodified from [torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py) (MIT, `training/OSNET_LICENSE.txt`, © 2018 Kaiyang Zhou).
- **Pretrained weights:** ImageNet `osnet_x1_0_imagenet.pth` from [huggingface.co/kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet) (no Market-1501 pretrained weights used).
- **Dataset & demo media:** Market-1501 (not included in repo); demo images in `samples/` are self-taken object photos (laptop and Bluetooth speaker), documented in [samples/SOURCES.md](samples/SOURCES.md).
- **AI use:** AI coding assistants drafted boilerplate scripts, FastAPI/SQLite endpoints, Docker/nginx configs, the React UI, test suites, and README/diagram drafts. I drove the open-set investigation and literature review, verified zero train/val ID overlap, asserted only classifier keys (`2/567`) were skipped at ImageNet load, checked PyTorch-vs-ONNX parity (`1.49e-8`), verified `19/19` tests and restart persistence from a fresh clone, benchmarked the cache speedup (`192.6 → 9.1 ms`), caught same-camera leakage in Phase 2, and inspected the failure crops pixel-by-pixel.
