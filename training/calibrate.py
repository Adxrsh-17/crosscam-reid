"""Calibrate open-set thresholds for baseline vs trained OSNet on VALIDATION only.

Computes closed-set (Rank-1, mAP) and open-set (20 partitions: 100 enrolled x 3 images,
50 strangers) metrics for both models, saves JSON results, and plots the FAR vs
known-rejected trade-off curve.

Official query/ and bounding_box_test/ are NEVER touched by this script.

Usage:
    $env:MARKET1501_DIR = "<path-to-Market-1501-v15.09.15>"
    python -m training.calibrate --checkpoint checkpoints/osnet_x1_0_s42_best.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from training.baseline_eval import load_imagenet_backbone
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
from training.train import MarketEvalDataset, OSNetReID


@torch.no_grad()
def extract_all(
    model: torch.nn.Module,
    paths: List[Path],
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, float]:
    ds = MarketEvalDataset(paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    model.eval()
    for imgs in loader:
        out = model(imgs.to(device))
        feats.append(out.float().cpu().numpy())
    elapsed = time.perf_counter() - t0
    return l2_normalize(np.concatenate(feats, axis=0)), elapsed


def evaluate_model(
    name: str,
    model: torch.nn.Module,
    paths: List[Path],
    pids: List[int],
    cams: List[int],
    device: torch.device,
    seed: int = 42,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    feats, elapsed = extract_all(model, paths, device=device)
    ms_per_img = (elapsed / len(paths)) * 1000.0
    dist_mat = cosine_distance_matrix(feats, feats)

    q_idx, g_idx = build_val_query_gallery_indices(pids, cams, seed=seed)
    closed = evaluate_closed_set(
        dist_mat[np.ix_(q_idx, g_idx)],
        q_pids=[pids[i] for i in q_idx],
        q_cams=[cams[i] for i in q_idx],
        g_pids=[pids[i] for i in g_idx],
        g_cams=[cams[i] for i in g_idx],
    )

    pools = run_open_set_partitions(
        dist_mat,
        pids=pids,
        cams=cams,
        n_enrolled=100,
        n_strangers=50,
        enroll_per_id=3,
        num_partitions=20,
        seed=seed,
    )

    op_points: Dict[str, dict] = {}
    for target_far in (0.01, 0.05, 0.10):
        thr = calibrate_threshold(pools.stranger_best_distances, target_far=target_far)
        m = compute_open_set_metrics(pools, thr)
        key = f"{int(target_far * 100)}%"
        op_points[key] = {
            "threshold": round(m.threshold, 6),
            "strangers_accepted": round(m.strangers_accepted, 6),
            "known_rejected": round(m.known_rejected, 6),
            "wrong_name": round(m.wrong_name, 6),
            "num_stranger_queries": m.num_stranger_queries,
            "num_known_queries": m.num_known_queries,
        }

    # Dense curve for plotting (FAR from 0.2% to 30%).
    fars = np.linspace(0.002, 0.30, 80)
    curve_far = []
    curve_frr = []
    for f in fars:
        thr = calibrate_threshold(pools.stranger_best_distances, target_far=float(f))
        m = compute_open_set_metrics(pools, thr)
        curve_far.append(m.strangers_accepted * 100.0)
        curve_frr.append(m.known_rejected * 100.0)

    print(f"\n=== {name} ===")
    print(f"Closed-set VAL: Rank-1={closed.rank1*100:.2f}%, mAP={closed.mAP*100:.2f}% ({ms_per_img:.2f} ms/img on {device})")
    for key, row in op_points.items():
        print(
            f"  target FAR {key:>3s}: thr={row['threshold']:.4f} | "
            f"strangers_accepted={row['strangers_accepted']*100:.2f}% | "
            f"known_rejected={row['known_rejected']*100:.2f}% | "
            f"wrong_name={row['wrong_name']*100:.2f}%"
        )

    summary = {
        "name": name,
        "device": str(device),
        "ms_per_image": round(ms_per_img, 2),
        "closed_set_val": {
            "rank1": round(closed.rank1, 6),
            "mAP": round(closed.mAP, 6),
            "valid_queries": closed.num_valid_queries,
            "skipped_queries": closed.num_skipped_queries,
            "gallery_size": int(len(g_idx)),
        },
        "open_set_val_20_partitions": op_points,
        "skipped_known_queries_open_set": pools.num_skipped_known_queries,
    }
    return summary, np.asarray(curve_far), np.asarray(curve_frr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/osnet_x1_0_s42_best.pt"))
    parser.add_argument("--val-ids", type=Path, default=Path("splits/val_ids.txt"))
    parser.add_argument("--out-json", type=Path, default=Path("training/logs/val_calibration.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("training/logs/val_tradeoff.png"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found at {args.checkpoint}. Run Phase 2 full training first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = get_dataset_dir()
    train_samples, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    val_pids_list = load_id_list(args.val_ids)
    val_samples = filter_by_pids(train_samples, val_pids_list)
    paths = [s.path for s in val_samples]
    pids = [s.pid for s in val_samples]
    cams = [s.camid for s in val_samples]
    print(f"Validation set: {len(val_samples)} images, {len(val_pids_list)} IDs | device={device}")

    # 1. Baseline (untrained ImageNet OSNet x1.0)
    base_model = load_imagenet_backbone(args.weights, num_classes=1000).to(device)
    base_summary, base_far, base_frr = evaluate_model(
        "Baseline OSNet x1.0 (no training)", base_model, paths, pids, cams, device, seed=args.seed
    )

    # 2. Trained OSNetReID
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    num_classes = state["classifier.weight"].shape[0]
    trained_model = OSNetReID(num_classes=num_classes).to(device)
    trained_model.load_state_dict(state)
    trained_epoch = ckpt.get("epoch")
    trained_summary, tr_far, tr_frr = evaluate_model(
        f"Trained OSNet x1.0 (epoch {trained_epoch})", trained_model, paths, pids, cams, device, seed=args.seed
    )

    payload = {
        "split": "validation_only (150 IDs from bounding_box_train)",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": trained_epoch,
        "seed": args.seed,
        "baseline": base_summary,
        "trained": trained_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved calibration JSON -> {args.out_json}")

    # Save trade-off plot
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(base_far, base_frr, label="Baseline OSNet x1.0 (no training)", linewidth=2, linestyle="--")
    ax.plot(tr_far, tr_frr, label=f"Trained OSNet x1.0 (epoch {trained_epoch})", linewidth=2.2)
    for key in ("1%", "5%", "10%"):
        pt = trained_summary["open_set_val_20_partitions"][key]
        ax.scatter([pt["strangers_accepted"] * 100], [pt["known_rejected"] * 100], zorder=5)
        ax.annotate(
            f"{key} (thr={pt['threshold']:.3f})",
            (pt["strangers_accepted"] * 100, pt["known_rejected"] * 100),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xlabel("Strangers accepted (%) [FAR]")
    ax.set_ylabel("Known targets rejected (%) [FRR]")
    ax.set_title("Open-Set Trade-Off Curve (Validation: 20 partitions, 100 known x 3, 50 strangers)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_plot, dpi=150)
    print(f"Saved trade-off plot -> {args.out_plot}")


if __name__ == "__main__":
    main()
