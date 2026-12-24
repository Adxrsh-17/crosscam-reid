# Demo Sample Image Sources

All four demo images in `samples/` are **self-taken photographs of personal objects** captured by the author (no Market-1501 images, no AI-generated images, and no real people). Backgrounds were cleaned for clear single-object framing and saved as RGB JPEGs (`quality=92`, max side `1280 px`).

| File | Subject | Size | Role |
|---|---|---:|---|
| `laptop_enrol_front.jpg` | Lenovo LOQ laptop — front view | `1280×960` (`121 KB`) | Enrol target `laptop` (view 1) |
| `laptop_enrol_side.jpg` | Lenovo LOQ laptop — side view | `1280×960` (`60 KB`) | Enrol target `laptop` (view 2) |
| `laptop_query_rear.jpg` | Lenovo LOQ laptop — rear view | `1280×960` (`75 KB`) | Known query (`d=0.3882` min) |
| `speaker_stranger.jpg` | Portable Bluetooth speaker (blue LED) | `960×1280` (`39 KB`) | Unknown/stranger query (`d=0.6877` min) |

## Verified Distances (`model_service/model.onnx`, `thr=0.4340`)

Measured with the shipped CPU ONNX model and exact `model_service/inference.py` preprocessing (`128×256` bilinear RGB, ImageNet normalization, L2-normalized 512-d embeddings, cosine distance `1 - dot(a, b)`):

- `laptop_enrol_front.jpg` vs `laptop_enrol_side.jpg`: **`0.4683`**
- `laptop_query_rear.jpg` vs enrolled `laptop` (`front`: `0.4768`, `side`: `0.3882`) → min **`0.3882 <= 0.4340` → `known`**
- `speaker_stranger.jpg` vs enrolled `laptop` (`front`: `0.6877`, `side`: `0.7108`) → min **`0.6877 > 0.4340` → `new`**
