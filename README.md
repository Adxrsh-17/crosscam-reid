# Seen Before? Open-Set Re-Identification (RSKD Task CV-3)

Fine-tuned **OSNet x1.0** person re-identification service that can answer **`new`** for unseen identities, served locally on CPU with **FastAPI**, **ONNX Runtime**, **SQLite**, **React/Vite**, and **nginx** via Docker Compose.

## Run It

```bash
docker compose up --build -d
```

Open **http://127.0.0.1:8080**. Enrolled targets persist in a named Docker volume (`reid_data`) across `docker compose down` / `docker compose up -d` (omit `-v` to keep stored targets).

## API Examples

```bash
# 1. Health check
curl http://127.0.0.1:8080/health

# 2. Enrol a target (1 to 5 images)
curl -X POST http://127.0.0.1:8080/targets \
  -F "name=person_a" \
  -F "images=@path/to/view1.jpg" \
  -F "images=@path/to/view2.jpg"

# 3. Identify a query image (returns decision: "known" or "new", plus up to 5 closest)
curl -X POST http://127.0.0.1:8080/identify \
  -F "image=@path/to/query.jpg"
```

## Results

Measured on: **Windows 11 — AMD Ryzen 7 7435HS (8 cores / 16 threads), 23.7 GB RAM, RTX 4060 Laptop GPU (8 GB VRAM, training/batch eval only); serving runs CPU-only in Docker.**

Frozen cosine-distance thresholds (`1 - dot(a, b)`), calibrated **separately** on validation only (`splits/val_ids.txt`, 150 IDs, 20 partitions of 100 enrolled × 3 images + 50 strangers):
- Baseline OSNet x1.0 (untrained ImageNet): **`0.1800`**
- Trained OSNet x1.0 (`osnet_x1_0_s42_ep60`, shipped `model_service/model.onnx`): **`0.4340`**

### Official Test Set (`query/` 3,368 vs `bounding_box_test/` 15,913 incl. 2,798 `0000` distractors, `-1` dropped, 750 IDs, 5 seeds `[101..105]`, `N=600` targets / `150` strangers)

| MODEL | RANK-1 | MAP | STRANGERS ACCEPTED | KNOWN REJECTED |
|---|---:|---:|---:|---:|
| Baseline, no training (`thr=0.1800`) | 14.73% | 4.46% | 10.08% ± 1.17% | 88.52% ± 0.53% |
| Your trained model (`thr=0.4340`) | 89.43% | 75.75% | 8.46% ± 1.77% | 39.15% ± 0.61% |

*(Wrong name at `N=600`: baseline `9.19% ± 0.46%`, trained `2.60% ± 0.41%`. Same-ID same-camera matches removed; no re-ranking or flip averaging.)*

**Validation Set (`splits/val_ids.txt`, 150 IDs, 2,386 images; `splits/train_ids.txt`, 601 IDs):**
- Baseline (`0.1800`): `Rank-1=21.51%`, `mAP=10.38%`, `SA=5.00%`, `KR=92.12%`, `WN=4.72%`
- Trained (`0.4340`): `Rank-1=93.73%`, `mAP=85.50%`, `SA=5.01%`, `KR=40.57%`, `WN=2.05%`

## Threshold Choice & Cost

We selected the **5% strangers accepted** operating point on validation (`distance_limit = 0.4340`) because a false `"known"` silently assigns a stranger someone else's identity, while a false `"new"` triggers operator review. At 5% FAR on validation this costs **40.57% known rejected** (`2.05%` wrong name). For comparison: 1% FAR (`0.3058`) rejects **82.15%**; 10% FAR (`0.4970`) rejects **23.23%** while doubling false acceptances.

**Gallery-size drift (same frozen threshold `0.4340`, official test):**
- `N=25`: `SA=0.39% ± 0.23%`, `KR=41.97% ± 8.78%`, `WN=0.00%`
- `N=100`: `SA=1.93% ± 0.72%`, `KR=43.73% ± 1.67%`, `WN=0.14% ± 0.12%`
- `N=600`: `SA=8.46% ± 1.77%`, `KR=39.15% ± 0.61%`, `WN=2.60% ± 0.41%`

## One Design Decision & What It Cost

**Decision:** Store one L2-normalized 512-d embedding per enrolled image in SQLite (no averaging) and score queries using the **minimum cosine distance** across each target's images.  
**Why & cost:** Keeps distinct camera views separate and matches the exact validation calibration rule with zero extra dependencies. The cost is linear storage/search growth per image (Docker CPU: **`30.36 ms`/image** embedding, **`0.50 ms`** search for `1k×512`, **`1.38 ms`** for `10k×512`) and higher KR (`39.15%`–`43.73%`) than prototype/score-normalization methods tested below.

## Follow-Up Post-Hoc Open-Set Study (`feat/reduce-known-rejected`)

The shipped service remains frozen at tag `frozen-model` (`d27eb58`). On a separate research branch (`feat/reduce-known-rejected`, zero retraining), validation-selected inference rules were evaluated **post-hoc** once on official test with fixed validation thresholds (`training/logs/posthoc_official_test_results.json`):

| Method (fixed val threshold) | `N=100` SA / KR / WN | `N=600` SA / KR / WN | Note |
|---|---|---|
| `E0_min_ref` (`0.4340`, shipped) | `1.93% / 43.68% / 0.14%` | `8.46% / 39.13% / 2.60%` | Baseline Phase 5 rule |
| `E0_proto_m0.08` (`0.4782, m=0.08`) | `4.20% / 26.50% / 0.09%` | **`9.36% / 32.74% / 1.04%`** | Best fixed-threshold scaling |
| `E0_asnorm_k50_m0.8` (`2.6396, m=0.8`) | **`5.09% / 20.60% / 0.36%`** | `18.89% / 22.27% / 3.03%` | Strongest at calibrated `N=100`; needs `N`-aware threshold at `N=600` |
| `E0_evm_avg_a0.8_m0.05` (`0.6316, m=0.05`) | `3.99% / 21.96% / 0.23%` | `17.45% / 24.51% / 3.05%` | Same `N=600` drift without recalibration |

*(Validation carries mild selection optimism from sweeping multiple methods on 150 IDs, though `AS-norm` held up out-of-fold on disjoint `75→75` IDs and matched `5.09%` SA / `20.60%` KR at `N=100` on unseen test.)*

## What Still Fails & Known Limits

- **Five wrong matches (official test, seed 101; captions in `training/logs/five_wrong_matches_captions.md`; images kept locally in `_private/failures/` for video only):**
  1. Accepted stranger `1074` → `1247` (`d=0.2517`, `thr=0.4340`)
  2. Accepted stranger `0878` → `0531` (`d=0.2521`)
  3. Rejected known `0538` (top `0867` `d=0.6088`, true `0538` `d=1.1259`)
  4. Rejected known `1174` (top `1067` `d=0.5333`, true `1174` `d=1.0416`)
  5. Wrong name `1013` → `1199` (`d=0.2541`, true `1013` `d=0.4321`)
- **Closed-set & low-FAR headroom:** Trained on 601 IDs (60 epochs) rather than all 751 IDs; at 1% FAR on validation, even `AS-norm` only reaches `42.5%` TPIR.
- **Lighting & domain gap:** On darkened + low-res validation (`gamma=2.0, 0.4×`), frozen `E0` drops to `65.39%` mAP / `56.08%` KR. Domain-augmented `E7` + `AS-norm` recovers `78.36%` mAP / `31.22%` KR, but slightly hurts clean `E0_min` (`92.65%` R1, `43.59%` KR). Uncropped phone photos or vessels require domain data, wider aspect ratio, retraining, and recalibration.
- **No runtime `N`-adaptive threshold yet:** Growing the gallery 6× (`100→600`) raises `SA` sharply unless the threshold is recalibrated for `N` (especially for `AS-norm`/`EVM`).
- **Hashing experiment note:** Binary `ITQ_256b` (`32 B/img`, 64× smaller) drops `mAP` from `85.49% → 79.18%` and raises `KR` to `49.85%`. A simplified ridge `X-ICE` script used independent QR steps that broke cross-view alignment (`mAP=35.80%`) and is excluded from serving.

## Credits & AI Use

- **OSNet architecture:** Copied unmodified from [torchreid (`osnet.py`)](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py), MIT License (`training/OSNET_LICENSE.txt`, © 2018 Kaiyang Zhou).
- **ImageNet weights:** `osnet_x1_0_imagenet.pth` from [huggingface.co/kaiyangzhou/osnet](https://huggingface.co/kaiyangzhou/osnet) (no Market-1501 pretrained weights used).
- **Dataset:** Market-1501 (not included in this repository). Sample demo photos belong in `samples/` with sources in `samples/SOURCES.md`.
- **AI tools:** An AI coding assistant drafted boilerplate scripts, tests, Dockerfiles, nginx config, React UI, and documentation. All training, splits, calibration, ONNX parity (`min cosine = 1.000000`), official tests, and API checks were executed and verified locally on this machine.
