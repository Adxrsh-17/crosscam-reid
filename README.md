# Seen Before? Open-Set Re-Identification (RSKD Task CV-3)

Fine-tuned **OSNet x1.0** person re-identification service that can answer **`new`** for unseen identities, served CPU-only with **FastAPI**, **ONNX Runtime**, **SQLite**, **React/Vite**, and **nginx** via Docker Compose.

## Run It

```bash
docker compose up --build -d
```

Open **http://127.0.0.1:8080**. Enrolled targets persist in a named Docker volume (`reid_data`) across `docker compose down` / `up -d` (omit `-v` to keep them).

## API Examples (using committed `samples/`)

```bash
# 1. Health check
curl http://127.0.0.1:8080/health

# 2. Enrol synthetic target person_a (2 views)
curl -X POST http://127.0.0.1:8080/targets \
  -F "name=person_a" \
  -F "images=@samples/person_a_enrol_front.jpg" \
  -F "images=@samples/person_a_enrol_side.jpg"

# 3. Identify known rear-view query -> "known" (d=0.2575 <= 0.4340)
curl -X POST http://127.0.0.1:8080/identify \
  -F "image=@samples/person_a_query_rear.jpg"

# 4. Identify stranger query -> "new" (d=0.7159 > 0.4340)
curl -X POST http://127.0.0.1:8080/identify \
  -F "image=@samples/person_b_stranger.jpg"
```

## Results

**Measured on:** Windows 11 laptop — AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, RTX 4060 Laptop GPU (8 GB, training only); Docker serving is **CPU-only** (`557 MB` image, `77.6 MiB` RAM, no PyTorch, **`~24–30 ms`/image**).

Thresholds (cosine distance `1 - dot(a, b)`, calibrated **separately** on validation only — `splits/val_ids.txt`, 150 IDs, 20 partitions × 100 enrolled × 3 images + 50 strangers): baseline **`0.1800`**, trained **`0.4340`** (`osnet_x1_0_s42_ep60`).

### Official Test Set (`query/` 3,368 vs `bounding_box_test/` 15,913 incl. 2,798 `0000` distractors, `-1` dropped, 750 IDs, seeds `[101..105]`, `N=600` targets / `150` strangers)

| MODEL | RANK-1 | MAP | STRANGERS ACCEPTED | KNOWN REJECTED |
|---|---:|---:|---:|---:|
| Baseline, no training (`thr=0.1800`) | 14.73% | 4.46% | 10.08% ± 1.17% | 88.52% ± 0.53% |
| Your trained model (`thr=0.4340`) | 89.43% | 75.75% | 8.46% ± 1.77% | 39.15% ± 0.61% |

*(Wrong name at `N=600`: baseline `9.19%`, trained `2.60%`. Validation at `0.4340`: `93.73%` R1, `85.50%` mAP, `5.01%` SA, `40.57%` KR, `2.05%` WN.)*

**Why 5% FAR & gallery-size drift:** A false `"known"` silently mislabels a stranger, whereas a false `"new"` asks an operator to review. At 1% FAR (`0.3058`), val KR jumps to `82.15%`; at 10% FAR (`0.4970`), KR drops to `23.23%` while doubling false accepts. At fixed `0.4340` on official test, SA drifts with gallery size `N`: `0.39%` (`N=25`) → `1.93%` (`N=100`) → `8.46%` (`N=600`). See [docs/posthoc_open_set_study.md](docs/posthoc_open_set_study.md) for follow-up zero-retrain experiments (`E0_proto_m0.08`, `AS-norm`, `EVM`).

## One Design Decision & What It Cost

Store one L2-normalized 512-d embedding per enrolled image in SQLite (no averaging) and score queries by the **minimum cosine distance** across each target's images. This preserves distinct camera views and matches calibration exactly, but storage and lookup grow linearly per image and KR is higher than prototype/score-normalization rules (see `docs/posthoc_open_set_study.md`).

## What Still Fails

- **Five wrong matches (official test, seed 101; captions in [training/logs/five_wrong_matches_captions.md](training/logs/five_wrong_matches_captions.md); images shown in video only):** two same-outfit lookalikes (`1074→1247` `0.2517`, `0878→0531` `0.2521`), two likely Market-1501 mislabels (`0538` true `1.1259`, `1174` true `1.0416`), and one lookalike + head-cropped true box (`1013→1199` `0.2541`, true `0.4321`).
- **Domain gap & scaling:** Trained on 601 IDs (60 epochs) of `128×256` pedestrian crops; uncropped scenes, low light, or vessels need domain data, wider aspect ratio, retraining, and `N`-aware recalibration.

## Credits & AI Use

- **Code & data:** OSNet unmodified from [torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py) (MIT, `training/OSNET_LICENSE.txt`, © 2018 Kaiyang Zhou); ImageNet weights from [huggingface.co/kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet); Market-1501 (not included); synthetic `samples/` credited in [samples/SOURCES.md](samples/SOURCES.md).
- **AI use:** An AI coding assistant drafted boilerplate scripts, Docker/nginx configs, React UI, test suites, synthetic demo samples, and README edits. I reviewed the code, ran all training/calibration/official-test scripts locally, verified ONNX vs PyTorch parity (`max_abs_diff = 1.49e-8`), verified unit/API/lifecycle tests and fresh-clone Docker startup, and audited every log before committing.
