<div align="center">

<img src="docs/diagrams/banner.svg" alt="crosscam-reid — Open-set cross-camera person re-identification" width="100%"/>

<br/>

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![ONNX Runtime CPU](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Docker Compose](https://img.shields.io/badge/Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![MIT License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

<br/>

[Quick Start](#quick-start) · [Results](#results) · [Architecture](#architecture) · [API](#api) · [Troubleshooting](#troubleshooting)

</div>

---

Cross-camera person re-identification packaged as a single-command, CPU-only lookup service. Enrol a target with 1–5 images and query another camera to match the top five or reject unseen strangers as **`new`**.

## About

- **Open-set matching:** Balances false accepts against false rejects instead of forcing every stranger onto a target.
- **Why Market-1501:** Public vessel datasets are small, so we benchmark on Market-1501 (1,501 IDs, 6 cameras).
- **What it isn't:** No SOTA chase, multi-dataset training, face recognition, or real vessel/night validation yet.

---

## Quick Start

```bash
git clone https://github.com/Adxrsh-17/crosscam-reid.git
cd crosscam-reid
docker compose up --build -d --wait
```

Open **http://127.0.0.1:8080**. Enrolled targets persist on Docker volume `reid_data` across restarts (omit `-v` on `down`).

---

## Results

| MODEL | RANK-1 | MAP | STRANGERS ACCEPTED | KNOWN REJECTED |
|---|---:|---:|---:|---:|
| Baseline, no training (`thr=0.1800`) | 14.73% | 4.46% | 10.08% ± 1.17% | 88.52% ± 0.53% |
| **Fine-tuned OSNet x1.0 (`thr=0.4340`)** | **89.43%** | **75.75%** | **8.46% ± 1.77%** | **39.15% ± 0.61%** |

<sub>Official test set: `query/` (3,368) vs `bounding_box_test/` (15,913 incl. 2,798 `0000` distractors, `-1` dropped, 750 IDs, seeds `[101..105]`, `N=600` targets / `150` strangers). Wrong name at `N=600`: baseline `9.19%`, trained `2.60%`.</sub>

**Measured on:** Windows 11 laptop, AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, RTX 4060 Laptop GPU (8 GB, training only); Docker serving is CPU-only.

<details>
<summary><b>Validation Operating Points, Gallery Drift & Post-hoc Branches</b></summary>

Validation (`osnet_x1_0_s42_ep60`, 150 IDs, 20 partitions, `N=100` × 3 enrolled vs 50 strangers): `93.73%` Rank-1 and `85.50%` mAP.

| Operating Point | Threshold | Strangers Accepted | Known Rejected | Wrong Name |
|---|---:|---:|---:|---:|
| Strict (1% FAR) | `0.3058` | 1.01% | 82.15% | 0.79% |
| **Chosen (5% FAR)** | **`0.4340`** | **5.01%** | **40.57%** | **2.05%** |
| Loose (10% FAR) | `0.4970` | 10.00% | 23.23% | 2.86% |

- **Why 5% FAR:** A false `known` silently mislabels a stranger, while a false `new` routes a clip for human review. Tightening to 1% FAR doubles missed targets.
- **Gallery-size drift (`0.4340`, official test):** Strangers accepted rises from `0.39%` (`N=25`) to `1.93%` (`N=100`) to `8.46%` (`N=600`).
- **Post-hoc research (unmerged):** See [docs/posthoc_open_set_study.md](docs/posthoc_open_set_study.md) and isolated branches `feat/reduce-known-rejected` and `exp/openset-phase2` (`69de9b3`) for OSNN ratio (`d1/d2 ≤ 0.80`), `N`-aware AS-norm (`17.89% → 4.23%` SA at `N=600`), Weibull EVM sensitivity, and darkened/low-res proxy tests.

</details>

---

## Architecture

One Compose stack runs an **nginx** gateway serving the React UI and a CPU-only **FastAPI + ONNX Runtime** service with zero PyTorch inside.

<p align="center">
  <img src="docs/diagrams/architecture.png" alt="CrossCam Re-ID system architecture and request flow" width="100%"/>
</p>

<sub>Source: <a href="docs/diagrams/architecture.html">docs/diagrams/architecture.html</a></sub>

| Component | Stack | Size / RAM | Role |
|---|---|---|---|
| **Gateway** | `nginx:1.27-alpine` + React 19 / TS / Tailwind | `74.8 MB` / `~14 MiB` | Serves UI, refreshes all 7 SPA routes, `45 MB` limit (`413` JSON) |
| **Model Service** | `python:3.11-slim` + FastAPI + ONNX Runtime | `557 MB` / `~77.6 MiB` | CPU-only `model.onnx` (`8.34 MB`), `~24–30 ms`/img, no PyTorch |
| **Embedding Cache** | In-memory NumPy matrix (`store.py`) | Exact RAM scan | `192.6 ms → 9.1 ms` at 2,000 targets / 6,000 images (`21.2×`) |
| **Storage** | SQLite (`reid.db`) + JPEG crops | Persistent volume | Separate 512-d vectors, SHA-256 hashes, audit log, q=92 crops |

> **Design trade-off:** Storing one L2-normalized 512-d vector per image (no averaging) and scoring by minimum cosine distance preserves distinct viewpoints and matches calibration exactly. The cost is linear per-image storage, vulnerability to one bad added photo, and higher known rejection than prototype or score-normalization rules.

---

## ML Workflow & Verification

All checkpoints, hyperparameters, and thresholds were chosen inside `bounding_box_train/` before a single official test pass after tag `frozen-model` (`d27eb58`).

<p align="center">
  <img src="docs/diagrams/workflow.png" alt="Leakage-free ML workflow from identity split to frozen test and post-hoc research" width="100%"/>
</p>

<sub>Source: <a href="docs/diagrams/workflow.html">docs/diagrams/workflow.html</a></sub>

<details>
<summary><b>Leakage-Control & Parity Rules</b></summary>

- **Disjoint splits:** `splits/train_ids.txt` (601), `splits/val_ids.txt` (150), and official test (750) never overlap; `-1` junk is dropped, `2,798` `0000` distractors stay, and same-ID same-camera pairs are removed.
- **No test tuning:** Validation calibrated both limits (`0.1800` baseline, `0.4340` trained) before running `training/final_test.py` once on seeds `[101..105]`.
- **ONNX parity:** Serving preprocessing matches evaluation exactly (`max_abs_diff = 1.49e-8` vs PyTorch).
- **Fail closed:** `GalleryStore` refuses startup and search on mixed `model_version`s and checks SQLite's 4-byte file change counter (offset 24) to detect external writes.
- **No dataset images:** Zero Market-1501 crops are committed to git.

</details>

---

## API

Use `curl.exe` on Windows PowerShell 5.1:

```bash
curl -X POST http://127.0.0.1:8080/identify -F "image=@samples/person_a_cam13_query.jpg"
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Returns model version, distance limit, and enrolled target count |
| `POST /targets` | Atomic enrolment (`name` + 1–5 `images`); `409` JSON on duplicate name |
| `POST /identify` | Returns `decision` (`known`/`new`), `distance`, `threshold`, and top-5 matches |

<details>
<summary><b>Full Endpoint Reference</b></summary>

| Endpoint | Purpose |
|---|---|
| `GET /targets` | List all enrolled targets and image counts |
| `GET /targets/{id}` | Inspect target history, images, and SHA-256 hashes |
| `POST /targets/check` | Check whether a target name already exists |
| `POST /targets/{id}/images` | Append images with partial success and duplicate detection |
| `PUT /targets/{id}/images` | Atomically replace all images while keeping the target ID |
| `PATCH /targets/{id}` | Rename an enrolled target |
| `DELETE /targets/{id}/images/{image_id}` | Remove one enrolment image and its embedding |
| `DELETE /targets/{id}` | Delete a target and its audit history |

</details>

---

## Failures & Vessel Roadmap

Five seed-101 official test mistakes were audited locally (images shown in video only): two outfit lookalikes, one head-cropped true box, and two confirmed Market-1501 mislabels.

- **Wider hull geometry:** Replace the tall `128×256` pedestrian aspect ratio with wider boat crops.
- **Night & cross-domain:** Collect paired day/night/IR data and explore Instance Normalization (`OSNet-IBN`/`AIN`).
- **Safe gallery updates:** Calibrate `N`-aware limits on larger validation sets and require operator approval before adding views.

<details>
<summary><b>Detailed Failure Cases (Seed 101) & Known Limits</b></summary>

Written captions: [training/logs/five_wrong_matches_captions.md](training/logs/five_wrong_matches_captions.md).

- **Accepted strangers (lookalikes):** `1074→1247` (`d=0.2517`), `0878→0531` (`d=0.2521`).
- **Wrong name (cropped box):** `1013→1199` (`d=0.2541`, true `d=0.4321`, true crop cut off above shoulders).
- **Confirmed mislabels:** `0538` (true `d=1.1259`) and `1174` (true `d=1.0416`) each have 19/21 matching crops and 2/21 `c5` crops showing a different person.
- **Known limits:** Fixed threshold drifts with `N`; linear RAM scan (IVF-PQ only needed at million-scale); `store.py` rounds to 6 decimals before `<=`; no total image cap per target; uploads are re-encoded as quality-92 JPEGs.

</details>

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `bind: address already in use` on `8080` | Stop the process or existing Compose stack holding `8080`. |
| PowerShell `curl` rejects `-F` | Use `curl.exe` instead of bare `curl`. |
| HTTP `400` or `413` JSON error | Check file format, 1–5 image limit, `8 MB` file cap (`400`), or `45 MB` body cap (`413`). |
| `ModelVersionMismatchError` | Stored DB vectors use a different `model_version`; re-embed or use a fresh volume. |

---

## Credits, Licences & AI Use

### Licences & Data
- **OSNet architecture:** Unmodified from [torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py) (MIT, `training/OSNET_LICENSE.txt`, © 2018 Kaiyang Zhou).
- **Pretrained weights:** ImageNet `osnet_x1_0_imagenet.pth` from [huggingface.co/kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet) (no Market-1501 pretrained weights).
- **Dataset & samples:** Market-1501 (not included in repo); 6 Apache-2.0 cross-camera CCTV demo crops from `Voxel51/reid-people-tracking` documented in [samples/SOURCES.md](samples/SOURCES.md).

### AI Use
- **What AI drafted:** Boilerplate scripts, FastAPI/SQLite endpoints, Docker/nginx configs, the React UI, test suites, and README/diagram drafts.
- **What I drove & verified:** Open-set research and literature review, zero train/val ID overlap, ImageNet key check (`565/567` loaded), `19/19` fresh-clone tests, restart persistence, cache benchmark verification, Phase 2 same-camera leakage fix, and pixel-level failure audits.
