"""Run the untrained ImageNet-pretrained OSNet x1.0 baseline on VALIDATION only.

Usage:
    $env:MARKET1501_DIR = "<path-to-Market-1501-v15.09.15>"
    python -m training.baseline_eval --weights weights/osnet_x1_0_imagenet.pth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import (
    build_val_query_gallery_indices,
    calibrate_threshold,
    compute_open_set_metrics,
    cosine_distance_matrix,
    evaluate_closed_set,
    l2_normalize,
    run_open_set_partitions,
)
from training.osnet import osnet_x1_0

IMG_SIZE = (128, 256)  # (width, height) for Pillow resize -> tensor (3, 256, 128)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_imagenet_backbone(weights_path: Path, num_classes: int = 1000) -> torch.nn.Module:
    """Build OSNet x1.0 with pretrained=False and load ImageNet weights strictly.

    Asserts that every non-classifier backbone key loads with matching shape.
    """
    model = osnet_x1_0(num_classes=num_classes, pretrained=False, loss="softmax")
    # osnet_x1_0_imagenet.pth from kaiyangzhou/osnet uses legacy pre-1.6 pickle format.
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    cleaned = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in checkpoint.items()
    }
    model_dict = model.state_dict()

    to_load = {}
    skipped_ckpt_keys = []
    for k, v in cleaned.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            to_load[k] = v
        else:
            skipped_ckpt_keys.append(k)

    missing_model_keys = [k for k in model_dict if k not in to_load]

    # Assert only classifier keys may be skipped/missing.
    bad_ckpt = [k for k in skipped_ckpt_keys if not k.startswith("classifier.")]
    bad_model = [k for k in missing_model_keys if not k.startswith("classifier.")]
    assert not bad_ckpt, f"Unexpected skipped checkpoint keys: {bad_ckpt}"
    assert not bad_model, f"Unexpected missing backbone keys: {bad_model}"

    model.load_state_dict(to_load, strict=False)
    model.eval()
    print(
        f"Loaded {len(to_load)}/{len(model_dict)} keys from {weights_path.name} "
        f"(skipped classifier keys: ckpt={skipped_ckpt_keys}, model={missing_model_keys})"
    )
    return model


def preprocess_image(path: Path) -> np.ndarray:
    """Resize with Pillow bilinear and normalise with ImageNet mean/std."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    paths: List[Path],
    batch_size: int = 64,
) -> Tuple[np.ndarray, float]:
    """Extract L2-normalised 512-d features on CPU. Returns (features, elapsed_sec)."""
    all_feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        batch = np.stack([preprocess_image(p) for p in batch_paths], axis=0)
        tensor = torch.from_numpy(batch)
        feats = model(tensor).cpu().numpy()
        all_feats.append(feats)
        if (start // batch_size) % 10 == 0 or start + batch_size >= len(paths):
            done = min(start + batch_size, len(paths))
            print(f"  extracted {done}/{len(paths)} images...")
    elapsed = time.perf_counter() - t0
    features = l2_normalize(np.concatenate(all_feats, axis=0))
    return features, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--val-ids", type=Path, default=Path("splits/val_ids.txt"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("training/logs/baseline_val_results.json"))
    args = parser.parse_args()

    # Load validation split ONLY (subset of bounding_box_train).
    root = get_dataset_dir()
    train_samples, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    val_pids = load_id_list(args.val_ids)
    val_samples = filter_by_pids(train_samples, val_pids)
    print(f"Validation set: {len(val_samples)} images across {len(val_pids)} IDs")

    model = load_imagenet_backbone(args.weights, num_classes=1000)

    paths = [s.path for s in val_samples]
    pids = [s.pid for s in val_samples]
    cams = [s.camid for s in val_samples]

    feats, elapsed = extract_features(model, paths, batch_size=args.batch_size)
    ms_per_img = (elapsed / len(paths)) * 1000.0
    print(f"Feature shape: {feats.shape} | {elapsed:.1f}s total ({ms_per_img:.1f} ms/img CPU)")

    # Closed-set evaluation on validation (1 image per ID per camera as query).
    dist_mat = cosine_distance_matrix(feats, feats)
    q_idx, g_idx = build_val_query_gallery_indices(pids, cams, seed=42)
    closed_dist = dist_mat[np.ix_(q_idx, g_idx)]
    closed_res = evaluate_closed_set(
        closed_dist,
        q_pids=[pids[i] for i in q_idx],
        q_cams=[cams[i] for i in q_idx],
        g_pids=[pids[i] for i in g_idx],
        g_cams=[cams[i] for i in g_idx],
    )
    print(
        f"Closed-set VAL: Rank-1={closed_res.rank1*100:.2f}%, mAP={closed_res.mAP*100:.2f}% "
        f"(valid_q={closed_res.num_valid_queries}, skipped_q={closed_res.num_skipped_queries}, "
        f"gallery={len(g_idx)})"
    )

    # Open-set evaluation on validation (20 partitions: 100 enrolled x 3 imgs, 50 strangers).
    pools = run_open_set_partitions(
        dist_mat,
        pids=pids,
        cams=cams,
        n_enrolled=100,
        n_strangers=50,
        enroll_per_id=3,
        num_partitions=20,
        seed=42,
    )
    open_table: Dict[str, dict] = {}
    for target_far in (0.01, 0.05, 0.10):
        thr = calibrate_threshold(pools.stranger_best_distances, target_far=target_far)
        m = compute_open_set_metrics(pools, thr)
        key = f"{int(target_far * 100)}%"
        open_table[key] = {
            "threshold": round(m.threshold, 6),
            "strangers_accepted": round(m.strangers_accepted, 6),
            "known_rejected": round(m.known_rejected, 6),
            "wrong_name": round(m.wrong_name, 6),
            "num_stranger_queries": m.num_stranger_queries,
            "num_known_queries": m.num_known_queries,
        }
        print(
            f"Open-set VAL (target FAR {key}): thr={m.threshold:.4f} | "
            f"strangers_accepted={m.strangers_accepted*100:.2f}% | "
            f"known_rejected={m.known_rejected*100:.2f}% | "
            f"wrong_name={m.wrong_name*100:.2f}%"
        )

    payload = {
        "model": "osnet_x1_0_imagenet_baseline (untrained)",
        "weights": str(args.weights),
        "split": "validation_only (150 IDs from bounding_box_train)",
        "num_val_images": len(val_samples),
        "num_val_ids": len(val_pids),
        "cpu_ms_per_image": round(ms_per_img, 2),
        "closed_set_val": {
            "rank1": round(closed_res.rank1, 6),
            "mAP": round(closed_res.mAP, 6),
            "valid_queries": closed_res.num_valid_queries,
            "skipped_queries": closed_res.num_skipped_queries,
            "gallery_size": int(len(g_idx)),
        },
        "open_set_val_20_partitions": open_table,
        "skipped_known_queries_open_set": pools.num_skipped_known_queries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
