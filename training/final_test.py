"""One-time official Market-1501 test evaluation (Phase 5).

Model and thresholds are FROZEN:
  - Baseline (untrained ImageNet OSNet x1.0): threshold = 0.1800
  - Trained model (shipped model_service/model.onnx): threshold = 0.4340

Fixed seeds for the 5 open-set partitions: [101, 102, 103, 104, 105]

Usage:
    $env:MARKET1501_DIR = "<path-to-Market-1501-v15.09.15>"
    python -m training.final_test --confirm-frozen-test
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

from training.baseline_eval import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_imagenet_backbone
from training.data import Sample, get_dataset_dir, load_folder
from training.evaluate import (
    cosine_distance_matrix,
    evaluate_closed_set,
    l2_normalize,
)

# Frozen constants (never retune on test data).
BASELINE_THRESHOLD = 0.1800
TRAINED_THRESHOLD = 0.4340
PARTITION_SEEDS = [101, 102, 103, 104, 105]
TARGET_COUNTS = [25, 100, 600]
ENROLL_PER_ID = 3
NUM_STRANGERS = 150


def preprocess_pil(path: Path) -> np.ndarray:
    """Exact serving preprocessing: Pillow bilinear (128, 256) + ImageNet mean/std."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def extract_onnx(onnx_path: Path, paths: List[Path], batch_size: int = 64) -> Tuple[np.ndarray, float]:
    """Extract L2-normalised embeddings using the shipped CPU ONNX model."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(paths), batch_size):
        batch = np.stack([preprocess_pil(p) for p in paths[start : start + batch_size]], axis=0)
        out = sess.run([out_name], {in_name: batch})[0]
        feats.append(out.astype(np.float32))
        if (start // batch_size) % 25 == 0 or start + batch_size >= len(paths):
            print(f"  [ONNX] {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    elapsed = time.perf_counter() - t0
    return l2_normalize(np.concatenate(feats, axis=0)), elapsed


def extract_baseline_torch(weights_path: Path, paths: List[Path], batch_size: int = 64) -> Tuple[np.ndarray, float]:
    """Extract L2-normalised embeddings for the untrained ImageNet OSNet baseline."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_imagenet_backbone(weights_path, num_classes=1000).to(device)
    model.eval()

    feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch = np.stack([preprocess_pil(p) for p in paths[start : start + batch_size]], axis=0)
            out = model(torch.from_numpy(batch).to(device))
            feats.append(out.float().cpu().numpy())
            if (start // batch_size) % 25 == 0 or start + batch_size >= len(paths):
                print(f"  [BASE/{device}] {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    elapsed = time.perf_counter() - t0
    return l2_normalize(np.concatenate(feats, axis=0)), elapsed


def run_open_set_single_partition(
    dist_mat: np.ndarray,
    q_pids: np.ndarray,
    q_cams: np.ndarray,
    g_pids: np.ndarray,
    g_cams: np.ndarray,
    threshold: float,
    n_enrolled: int,
    n_strangers: int,
    enroll_per_id: int,
    seed: int,
    collect_failures: bool = False,
) -> Tuple[Dict[str, float], List[dict]]:
    """Evaluate one seeded open-set partition using query/ against enrolled gallery."""
    all_pids = sorted({int(p) for p in g_pids if p > 0} & {int(p) for p in q_pids if p > 0})
    assert 0 not in all_pids and -1 not in all_pids, "Distractor/junk ID leaked into eligible PIDs!"
    if n_enrolled + n_strangers > len(all_pids):
        raise ValueError(f"Need {n_enrolled}+{n_strangers} IDs, got {len(all_pids)}.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(all_pids)
    enrolled_pids = [int(p) for p in perm[:n_enrolled]]
    stranger_pids = set(int(p) for p in perm[n_enrolled : n_enrolled + n_strangers])
    enrolled_set = set(enrolled_pids)

    # Map pid -> gallery indices
    by_pid: Dict[int, List[int]] = {}
    for idx, pid in enumerate(g_pids):
        if pid in enrolled_set:
            by_pid.setdefault(int(pid), []).append(idx)

    enrolled_indices: List[int] = []
    for pid in enrolled_pids:
        idxs = list(by_pid.get(pid, []))
        rng.shuffle(idxs)
        enrolled_indices.extend(idxs[: min(enroll_per_id, len(idxs))])

    e_idx = np.asarray(enrolled_indices, dtype=np.int64)
    e_pids = g_pids[e_idx]
    e_cams = g_cams[e_idx]

    stranger_total = stranger_acc = 0
    known_total = known_rej = wrong_name = 0
    failures: List[dict] = []

    for qi in range(len(q_pids)):
        qp = int(q_pids[qi])
        qc = int(q_cams[qi])
        if qp not in enrolled_set and qp not in stranger_pids:
            continue

        valid = e_cams != qc
        if not np.any(valid):
            continue

        d = dist_mat[qi, e_idx[valid]]
        v_pids = e_pids[valid]
        v_gidx = e_idx[valid]
        best_pos = int(np.argmin(d))
        best_dist = float(d[best_pos])
        best_pid = int(v_pids[best_pos])
        best_gidx = int(v_gidx[best_pos])

        if qp in stranger_pids:
            stranger_total += 1
            if best_dist <= threshold:
                stranger_acc += 1
                if collect_failures:
                    failures.append({
                        "type": "accepted_stranger",
                        "qi": qi,
                        "q_pid": qp,
                        "q_cam": qc,
                        "pred_pid": best_pid,
                        "pred_gidx": best_gidx,
                        "pred_cam": int(g_cams[best_gidx]),
                        "pred_dist": best_dist,
                        "true_gidx": None,
                        "true_cam": None,
                        "true_dist": None,
                    })
        else:
            true_mask = v_pids == qp
            if not np.any(true_mask):
                continue
            known_total += 1
            true_d = d[true_mask]
            true_gidxs = v_gidx[true_mask]
            t_pos = int(np.argmin(true_d))
            true_dist = float(true_d[t_pos])
            true_gidx = int(true_gidxs[t_pos])

            if best_dist > threshold:
                known_rej += 1
                if collect_failures:
                    failures.append({
                        "type": "rejected_known",
                        "qi": qi,
                        "q_pid": qp,
                        "q_cam": qc,
                        "pred_pid": best_pid,
                        "pred_gidx": best_gidx,
                        "pred_cam": int(g_cams[best_gidx]),
                        "pred_dist": best_dist,
                        "true_gidx": true_gidx,
                        "true_cam": int(g_cams[true_gidx]),
                        "true_dist": true_dist,
                    })
            elif best_pid != qp:
                wrong_name += 1
                if collect_failures:
                    failures.append({
                        "type": "wrong_name",
                        "qi": qi,
                        "q_pid": qp,
                        "q_cam": qc,
                        "pred_pid": best_pid,
                        "pred_gidx": best_gidx,
                        "pred_cam": int(g_cams[best_gidx]),
                        "pred_dist": best_dist,
                        "true_gidx": true_gidx,
                        "true_cam": int(g_cams[true_gidx]),
                        "true_dist": true_dist,
                    })

    metrics = {
        "seed": seed,
        "n_enrolled": n_enrolled,
        "n_strangers": n_strangers,
        "strangers_accepted": stranger_acc / max(1, stranger_total),
        "known_rejected": known_rej / max(1, known_total),
        "wrong_name": wrong_name / max(1, known_total),
        "stranger_queries": stranger_total,
        "known_queries": known_total,
    }
    return metrics, failures


def summarize_partitions(rows: List[Dict[str, float]]) -> Dict[str, dict]:
    out = {}
    for key in ("strangers_accepted", "known_rejected", "wrong_name"):
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        out[key] = {
            "mean": round(float(vals.mean()), 6),
            "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6),
            "min": round(float(vals.min()), 6),
            "max": round(float(vals.max()), 6),
        }
    return out


def save_five_failures(
    failures: List[dict],
    q_samples: List[Sample],
    g_samples: List[Sample],
    threshold: float,
    out_dir: Path,
    captions_path: Path,
) -> List[dict]:
    """Select 5 diverse failures (at least 1 accepted stranger, 1 rejected known, wrong name).

    Images are saved under _private/failures/ ONLY. Text captions go to training/logs/.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    by_type: Dict[str, List[dict]] = {
        "accepted_stranger": [f for f in failures if f["type"] == "accepted_stranger"],
        "rejected_known": [f for f in failures if f["type"] == "rejected_known"],
        "wrong_name": [f for f in failures if f["type"] == "wrong_name"],
    }
    # Sort to get clear illustrative cases (most confident mistakes first).
    by_type["accepted_stranger"].sort(key=lambda x: x["pred_dist"])
    by_type["rejected_known"].sort(key=lambda x: -x["true_dist"])
    by_type["wrong_name"].sort(key=lambda x: x["pred_dist"])

    picked: List[dict] = []
    # 2 accepted strangers, 2 rejected known, 1 wrong name (fallback if any bucket short).
    plan = [
        ("accepted_stranger", 2),
        ("rejected_known", 2),
        ("wrong_name", 1),
    ]
    used_q = set()
    for t, count in plan:
        for f in by_type[t]:
            if len([p for p in picked if p["type"] == t]) >= count:
                break
            if f["qi"] in used_q:
                continue
            picked.append(f)
            used_q.add(f["qi"])
    # Fill up to 5 if needed.
    for t in ("wrong_name", "accepted_stranger", "rejected_known"):
        for f in by_type[t]:
            if len(picked) >= 5:
                break
            if f["qi"] not in used_q:
                picked.append(f)
                used_q.add(f["qi"])

    captions: List[str] = [
        "# Five Wrong Matches (Official Test, Partition Seed 101)",
        "",
        f"Threshold: `{threshold:.4f}`. Images are stored locally in `_private/failures/` only (never committed).",
        "",
    ]
    records: List[dict] = []
    for idx, f in enumerate(picked, start=1):
        qs = q_samples[f["qi"]]
        ps = g_samples[f["pred_gidx"]]
        ts = g_samples[f["true_gidx"]] if f["true_gidx"] is not None else None

        ncols = 3 if ts is not None else 2
        fig, axes = plt.subplots(1, ncols, figsize=(3 * ncols, 4))
        axes[0].imshow(Image.open(qs.path).convert("RGB"))
        axes[0].set_title(f"Query\nID {qs.pid:04d} c{qs.camid}", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(Image.open(ps.path).convert("RGB"))
        axes[1].set_title(f"Top Match ({f['type']})\nID {ps.pid:04d} c{ps.camid}\nd={f['pred_dist']:.4f}", fontsize=9)
        axes[1].axis("off")

        if ts is not None:
            axes[2].imshow(Image.open(ts.path).convert("RGB"))
            axes[2].set_title(f"Best True Match\nID {ts.pid:04d} c{ts.camid}\nd={f['true_dist']:.4f}", fontsize=9)
            axes[2].axis("off")

        fig.tight_layout()
        img_name = f"failure_{idx}_{f['type']}.png"
        fig.savefig(out_dir / img_name, dpi=140)
        plt.close(fig)

        caption = (
            f"{idx}. **{f['type']}** — Query ID `{qs.pid:04d}` (cam `{qs.camid}`) "
            f"matched ID `{ps.pid:04d}` (cam `{ps.camid}`) at distance `{f['pred_dist']:.4f}` "
            f"(threshold `{threshold:.4f}`)."
        )
        if ts is not None:
            caption += f" Best true gallery image: ID `{ts.pid:04d}` (cam `{ts.camid}`) at distance `{f['true_dist']:.4f}`."
        caption += f" Saved to `_private/failures/{img_name}`."
        captions.append(caption)
        records.append({
            "index": idx,
            "type": f["type"],
            "query": qs.path.name,
            "pred": ps.path.name,
            "pred_dist": round(f["pred_dist"], 6),
            "true": ts.path.name if ts else None,
            "true_dist": round(f["true_dist"], 6) if f["true_dist"] is not None else None,
            "image_file": f"_private/failures/{img_name}",
        })

    captions_path.parent.mkdir(parents=True, exist_ok=True)
    captions_path.write_text("\n".join(captions) + "\n", encoding="utf-8")
    return records


def run_synthetic_selftest() -> None:
    """Verify partition & metric logic on tiny synthetic data (no official sets touched)."""
    rng = np.random.default_rng(7)
    n_ids = 12
    q_pids = np.repeat(np.arange(1, n_ids + 1), 2)
    q_cams = np.tile(np.array([1, 2]), n_ids)
    g_pids = np.repeat(np.arange(1, n_ids + 1), 4)
    g_cams = np.tile(np.array([1, 2, 3, 4]), n_ids)

    # Orthogonal ideal embeddings per ID + small noise (deterministic separation)
    proto = np.eye(n_ids, dtype=np.float32)
    q_feats = l2_normalize(proto[q_pids - 1] + 0.05 * rng.standard_normal((len(q_pids), n_ids)).astype(np.float32))
    g_feats = l2_normalize(proto[g_pids - 1] + 0.05 * rng.standard_normal((len(g_pids), n_ids)).astype(np.float32))
    dmat = cosine_distance_matrix(q_feats, g_feats)

    closed = evaluate_closed_set(dmat, q_pids, q_cams, g_pids, g_cams)
    assert closed.rank1 == 1.0 and closed.mAP == 1.0, f"Expected perfect closed-set, got {closed}"

    m, _ = run_open_set_single_partition(
        dmat, q_pids, q_cams, g_pids, g_cams,
        threshold=0.3, n_enrolled=8, n_strangers=4, enroll_per_id=3, seed=101,
    )
    assert m["strangers_accepted"] == 0.0 and m["known_rejected"] == 0.0 and m["wrong_name"] == 0.0, f"Unexpected {m}"
    print("SYNTHETIC_SELFTEST_OK", {"closed_r1": closed.rank1, "closed_map": closed.mAP, "open_set": m})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true", help="Run synthetic logic test only.")
    parser.add_argument("--confirm-frozen-test", action="store_true", help="Explicitly run official test sets once.")
    parser.add_argument("--onnx", type=Path, default=Path("model_service/model.onnx"))
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--out-json", type=Path, default=Path("training/logs/final_test_results.json"))
    args = parser.parse_args()

    if args.selftest:
        run_synthetic_selftest()
        return

    if not args.confirm_frozen_test:
        raise SystemExit("Refusing to touch official test sets without --confirm-frozen-test.")

    root = get_dataset_dir()
    q_samples, q_drop, q_unm = load_folder(root / "query", keep_distractors=False)
    g_samples, g_drop, g_unm = load_folder(root / "bounding_box_test", keep_distractors=True)
    n_distractors = sum(1 for s in g_samples if s.pid == 0)
    print(f"query/: {len(q_samples)} images (dropped={q_drop}, unmatched={q_unm})")
    print(f"bounding_box_test/: {len(g_samples)} images (distractors_0000={n_distractors}, dropped={g_drop}, unmatched={g_unm})")

    q_paths = [s.path for s in q_samples]
    g_paths = [s.path for s in g_samples]
    q_pids = np.array([s.pid for s in q_samples], dtype=np.int64)
    q_cams = np.array([s.camid for s in q_samples], dtype=np.int64)
    g_pids = np.array([s.pid for s in g_samples], dtype=np.int64)
    g_cams = np.array([s.camid for s in g_samples], dtype=np.int64)

    eligible_test_pids = sorted({int(p) for p in g_pids if p > 0} & {int(p) for p in q_pids if p > 0})
    assert 0 not in eligible_test_pids and -1 not in eligible_test_pids
    assert len(eligible_test_pids) == 750, f"Expected 750 eligible test IDs, got {len(eligible_test_pids)}"
    print(f"Eligible test IDs (positive, in both query & gallery): {len(eligible_test_pids)} (0000 and -1 excluded)")

    results: Dict[str, dict] = {
        "computer": f"{platform.node()} ({platform.platform()}, {platform.processor()})",
        "partition_seeds": PARTITION_SEEDS,
        "enroll_per_id": ENROLL_PER_ID,
        "num_strangers": NUM_STRANGERS,
        "query_images": len(q_samples),
        "gallery_images_incl_0000": len(g_samples),
        "distractors_0000": n_distractors,
        "models": {},
    }

    for model_key, thr in [("baseline", BASELINE_THRESHOLD), ("trained_onnx", TRAINED_THRESHOLD)]:
        print(f"\n=== Evaluating {model_key} (frozen threshold={thr:.4f}) ===")
        if model_key == "baseline":
            qf, qt = extract_baseline_torch(args.weights, q_paths)
            gf, gt = extract_baseline_torch(args.weights, g_paths)
        else:
            qf, qt = extract_onnx(args.onnx, q_paths)
            gf, gt = extract_onnx(args.onnx, g_paths)

        dmat = cosine_distance_matrix(qf, gf)
        closed = evaluate_closed_set(dmat, q_pids, q_cams, g_pids, g_cams)
        print(f"Closed-set TEST: Rank-1={closed.rank1*100:.2f}%, mAP={closed.mAP*100:.2f}% (valid_q={closed.num_valid_queries}, skipped={closed.num_skipped_queries})")

        by_n: Dict[str, dict] = {}
        failures_for_trained: List[dict] = []
        for n_targets in TARGET_COUNTS:
            rows = []
            for seed in PARTITION_SEEDS:
                collect = (model_key == "trained_onnx" and n_targets == 600 and seed == PARTITION_SEEDS[0])
                m, fails = run_open_set_single_partition(
                    dmat, q_pids, q_cams, g_pids, g_cams,
                    threshold=thr, n_enrolled=n_targets, n_strangers=NUM_STRANGERS,
                    enroll_per_id=ENROLL_PER_ID, seed=seed, collect_failures=collect,
                )
                rows.append(m)
                if collect:
                    failures_for_trained = fails
            summ = summarize_partitions(rows)
            by_n[str(n_targets)] = {"summary": summ, "partitions": rows}
            print(
                f"  Open-set N={n_targets:3d}: "
                f"strangers_acc={summ['strangers_accepted']['mean']*100:.2f}%±{summ['strangers_accepted']['std']*100:.2f}% | "
                f"known_rej={summ['known_rejected']['mean']*100:.2f}%±{summ['known_rejected']['std']*100:.2f}% | "
                f"wrong_name={summ['wrong_name']['mean']*100:.2f}%±{summ['wrong_name']['std']*100:.2f}%"
            )

        entry = {
            "frozen_threshold": thr,
            "extract_time_query_s": round(qt, 2),
            "extract_time_gallery_s": round(gt, 2),
            "closed_set_test": {
                "rank1": round(closed.rank1, 6),
                "mAP": round(closed.mAP, 6),
                "valid_queries": closed.num_valid_queries,
                "skipped_queries": closed.num_skipped_queries,
            },
            "open_set_by_targets": by_n,
        }
        if model_key == "trained_onnx":
            entry["five_failures"] = save_five_failures(
                failures_for_trained, q_samples, g_samples, thr,
                out_dir=Path("_private/failures"),
                captions_path=Path("training/logs/five_wrong_matches_captions.md"),
            )
        results["models"][model_key] = entry

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved official test results -> {args.out_json}")


if __name__ == "__main__":
    main()
