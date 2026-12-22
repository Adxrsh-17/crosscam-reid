# Sample Images Sources

All demo images in this folder are **original synthetic images generated specifically for this repository** using Google Nano Banana (AI image generator). They depict fictional people only — **no real individuals, no copyrighted stock photos, and no Market-1501 images are included.**

| File | Resolution / Size | Role | Description | Source / License |
|---|---|---|---|---|
| `person_a_enrol_front.jpg` | 576×1024 (153 KB) | Enrol target `person_a` | Synthetic adult in crimson-red windbreaker, white tee, indigo jeans, white sneakers, black backpack — front view, concrete sidewalk | Self-generated synthetic image (Nano Banana); free for demo use in this repo |
| `person_a_enrol_side.jpg` | 576×1024 (159 KB) | Enrol target `person_a` | Same synthetic identity/outfit — three-quarter side view, stone-tiled courtyard | Self-generated synthetic image (Nano Banana); free for demo use in this repo |
| `person_a_query_rear.jpg` | 576×1024 (185 KB) | Known query (`person_a`) | Same synthetic identity/outfit — rear three-quarter angle walking away, asphalt park path | Self-generated synthetic image (Nano Banana); free for demo use in this repo |
| `person_b_stranger.jpg` | 576×1024 (180 KB) | Stranger query (`new`) | Different synthetic adult in sage-green hoodie, khaki cargo trousers, brown boots, yellow tote — brick plaza | Self-generated synthetic image (Nano Banana); free for demo use in this repo |

## Verified Results on Shipped `model_service/model.onnx` (`distance_limit = 0.4340`)

Measured with exact serving preprocessing (Pillow bilinear resize to `128×256`, ImageNet mean/std, L2-normalized cosine distance `1 - dot(a, b)`), after enrolling `person_a_enrol_front.jpg` + `person_a_enrol_side.jpg` as `person_a`:

| Query Image | Distance vs front | Distance vs side | Min Distance | Decision (`thr = 0.4340`) | Expected |
|---|---:|---:|---:|---|---|
| `person_a_query_rear.jpg` | `0.2884` | `0.2575` | **`0.2575`** | **`known`** | `known` |
| `person_b_stranger.jpg` | `0.7159` | `0.7577` | **`0.7159`** | **`new`** | `new` |

*(Additional reference distances: enrol front vs side = `0.1201`; rear A vs stranger B = `0.6515`.)*
