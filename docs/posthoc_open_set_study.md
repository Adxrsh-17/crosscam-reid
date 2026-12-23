# Post-Hoc Open-Set Study (`feat/reduce-known-rejected`)

The shipped service remains frozen at tag `frozen-model` (`d27eb58`, minimum cosine distance, threshold `0.4340`). This note summarizes follow-up inference-time experiments run on branch `feat/reduce-known-rejected` with **zero retraining** and **zero test-set tuning**.

## Validation Setup
- Split: `splits/val_ids.txt` (`150` IDs, `2,386` images), `20` seeded partitions (`100` enrolled × 3 images, `50` strangers), target `5%` strangers accepted (FAR).
- `splits/train_ids.txt` (`601` IDs, `10,550` images) was used strictly as the impostor bank / cohort for `EVM` and `AS-norm`.

## Key Post-Hoc Official Test Results (Seeds `[101..105]`, Fixed Val Thresholds)

Primary unbiased official test results remain Phase 5 (`training/logs/final_test_results.json`, `N=600`: `8.46%` SA, `39.15%` KR, `2.60%` WN). The table below evaluates fixed validation-chosen thresholds once on `query/` vs `bounding_box_test/` (`training/logs/posthoc_official_test_results.json` on `feat/reduce-known-rejected`):

| Method (fixed val threshold) | `N=25` SA / KR / WN | `N=100` SA / KR / WN *(calibrated size)* | `N=600` SA / KR / WN *(6× larger gallery)* |
|---|---|---|---|
| `E0_min_ref` (`0.4340`, shipped) | `0.39% / 41.97% / 0.00%` | `1.93% / 43.68% / 0.14%` | `8.46% / 39.13% / 2.60%` |
| `E0_proto` (`0.4407`) | `0.54% / 33.80% / 0.00%` | `2.65% / 34.27% / 0.41%` | `12.01% / 30.63% / 3.00%` |
| `E0_proto_m0.08` (`0.4782, m=0.08`) | `1.11% / 25.71% / 0.00%` | `4.20% / 26.50% / 0.09%` | **`9.36% / 32.74% / 1.04%`** |
| `E0_asnorm_k50` (`2.9755`) | `1.02% / 24.11% / 0.00%` | `4.16% / 22.97% / 0.59%` | `18.00% / 21.57% / 4.54%` |
| `E0_asnorm_k50_m0.8` (`2.6396, m=0.8`) | `1.47% / 20.88% / 0.00%` | **`5.09% / 20.60% / 0.36%`** | `18.89% / 22.27% / 3.03%` |
| `E0_evm_avg_a0.8_m0.05` (`0.6316, m=0.05`) | `1.02% / 21.09% / 0.00%` | `3.99% / 21.96% / 0.23%` | `17.45% / 24.51% / 3.05%` |

## Takeaways
- **No overfitting at `N=100`:** `E0_asnorm_k50_m0.8` hit `5.09%` SA (on the 5% target) and cut KR from `43.68%` → `20.60%` (`-23.08 pp`).
- **Gallery-size drift trap at `N=600`:** Without `N`-aware recalibration, `AS-norm` and `EVM` climbed to `18.89%` and `17.45%` SA. `E0_proto_m0.08` stayed at `9.36%` SA because the `d2 - d1 >= 0.08` margin tightens as `N` grows.
- **Validation optimism caveat:** Multiple inference sweeps shared the same `150` validation IDs (disjoint `75 → 75` split-half check still ranked `AS-norm > EVM > prototype > min`).
- **Hashing & domain robustness notes:** `ITQ_256b` (`32 B/img`, 64× smaller) drops val `mAP` from `85.49% → 79.18%` and raises `KR` to `49.85%`. A simplified ridge `X-ICE` script used independent QR steps that broke cross-view alignment (`mAP=35.80%`) and is excluded from serving. On darkened/low-res val (`gamma=2.0, 0.4×`), `E0` drops to `65.39%` mAP / `56.08%` KR; domain-augmented `E7` + `AS-norm` recovers `78.36%` mAP / `31.22%` KR while hurting clean `E0_min` (`92.65%` R1, `43.59%` KR).
