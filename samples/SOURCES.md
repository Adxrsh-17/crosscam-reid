# Demo Sample Image Sources

All six demo images in `samples/` are **real multi-camera CCTV pedestrian crops** sourced from the openly licensed **`Voxel51/reid-people-tracking`** dataset on Hugging Face (**Apache-2.0 license**). No Market-1501 images and no AI-generated images are committed here.

- **Upstream dataset:** [Voxel51/reid-people-tracking](https://huggingface.co/datasets/Voxel51/reid-people-tracking)
- **Licence:** Apache License 2.0 (`apache-2.0`)
- **Format:** Vertical ~2:1 RGB JPEG crops matching our OSNet `128×256` input aspect ratio

| File | Upstream File (`global_id`, camera) | Size | Role |
|---|---|---:|---|
| `person_a_cam16_enrol_1.jpg` | `person_Cam16_1761165116_2117_1438_197.jpg` (`gid=0`, `Cam16`) | `133×266` (`12 KB`) | Enrol target `Person A` (view 1) |
| `person_a_cam16_enrol_2.jpg` | `person_Cam16_1761165117_2117_1424_150.jpg` (`gid=0`, `Cam16`) | `124×248` (`11 KB`) | Enrol target `Person A` (view 2) |
| `person_a_cam16_enrol_3.jpg` | `person_Cam16_1761165115_2117_1455_260.jpg` (`gid=0`, `Cam16`) | `153×305` (`12 KB`) | Enrol target `Person A` (view 3) |
| `person_a_cam13_query.jpg` | `person_Cam13_1761164679_67_868_292.jpg` (`gid=0`, `Cam13`) | `217×433` (`28 KB`) | Cross-camera known query (`d=0.4132` min) |
| `person_b_cam13_stranger.jpg` | `person_Cam13_1761165386_1438_1444_17.jpg` (`gid=7`, `Cam13`) | `154×308` (`15 KB`) | Stranger query (`d=0.7742` min) |
| `person_c_cam16_stranger.jpg` | `person_Cam16_1761165170_2189_1287_159.jpg` (`gid=2`, `Cam16`) | `162×324` (`15 KB`) | Stranger query (`d=0.7751` min) |

## Verified Distances (`model_service/model.onnx`, `thr=0.4340`)

Measured with the shipped CPU ONNX model and exact `model_service/inference.py` preprocessing (`128×256` bilinear RGB, ImageNet normalization, L2-normalized 512-d embeddings, cosine distance `1 - dot(a, b)`):

- `person_a_cam13_query.jpg` vs enrolled `Person A` (`enrol_1`: `0.4132`, `enrol_2`: `0.4230`, `enrol_3`: `0.4797`) → min **`0.4132 <= 0.4340` → `known`**
- `person_b_cam13_stranger.jpg` vs enrolled `Person A` (`enrol_1`: `0.7921`, `enrol_2`: `0.7742`, `enrol_3`: `0.8584`) → min **`0.7742 > 0.4340` → `new`**
- `person_c_cam16_stranger.jpg` vs enrolled `Person A` (`enrol_1`: `0.8376`, `enrol_2`: `0.7751`, `enrol_3`: `0.9063`) → min **`0.7751 > 0.4340` → `new`**
