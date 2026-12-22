"""Part 2 no-retraining experiments (E2+, E8, E9) on VALIDATION only.

Extends training/experiments.py per CV3_Improvement_Plan_2.md:
  - E2+: Element-wise max pooling (L2-normalised) across enrolled target images
  - E8:  Per camera-pair Rank-1, mAP, and known rejected on validation
  - E9:  Open-world TTR vs FTR curve (set and individual) at 0.1, 1, 5, 10, 20, 30% FTR
         (flags 0.1% reliability based on number of stranger queries)

Never touches official query/ or bounding_box_test/.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import cosine_distance_matrix, l2_normalize
from training.experiments import extract_features_torch


def eval_max_pool_prototype(
    feats: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    n_enrolled: int = 100,
    n_strangers: int = 50,
    enroll_per_id: int = 3,
    num_partitions: int = 20,
    seed: int = 42,
) -> dict:
    """E2+: element-wise max pooling (then L2-normalise) across enrolled images per target."""
    by_pid = {p: np.flatnonzero(pids == p) for p in sorted({int(x) for x in pids if x > 0})}
    all_pids = sorted(by_pid.keys())
    rng = np.random.default_rng(seed)

    part_kd, part_ok, part_sd = [], [], []
    for _ in range(num_partitions):
        perm = rng.permutation(all_pids)
        enrolled_pids = [int(p) for p in perm[:n_enrolled]]
        stranger_pids = [int(p) for p in perm[n_enrolled : n_enrolled + n_strangers]]

        enrolled_by_pid: Dict[int, np.ndarray] = {}
        known_q: List[int] = []
        for pid in enrolled_pids:
            idxs = by_pid[pid].copy()
            rng.shuffle(idxs)
            k = min(enroll_per_id, len(idxs))
            enrolled_by_pid[pid] = idxs[:k]
            known_q.extend(int(i) for i in idxs[k:])
        stranger_q = [int(i) for pid in stranger_pids for i in by_pid[pid]]

        def score(qi: int) -> Tuple[int, float]:
            qc = cams[qi]
            best_pid, best_d = -1, 999.0
            for pid, eidxs in enrolled_by_pid.items():
                ve = eidxs[cams[eidxs] != qc]
                if len(ve) == 0:
                    continue
                proto = np.max(feats[ve], axis=0)
                proto = proto / max(float(np.linalg.norm(proto)), 1e-12)
                d = float(1.0 - np.dot(feats[qi], proto))
                if d < best_d:
                    best_d = d
                    best_pid = pid
            return best_pid, best_d

        kd, ok = [], []
        for qi in known_q:
            qp, qc = int(pids[qi]), int(cams[qi])
            if not np.any(cams[enrolled_by_pid[qp]] != qc):
                continue
            bp, bd = score(qi)
            kd.append(bd)
            ok.append(bp == qp)
        sd = [score(qi)[1] for qi in stranger_q]
        part_kd.append(np.asarray(kd, dtype=np.float64))
        part_ok.append(np.asarray(ok, dtype=bool))
        part_sd.append(np.asarray(sd, dtype=np.float64))

    pool_sd = np.concatenate(part_sd)
    thr = float(np.quantile(pool_sd, 0.05))
    kr_list, wn_list, sa_list = [], [], []
    for kd, ok, sd in zip(part_kd, part_ok, part_sd):
        acc = kd <= thr
        sa_list.append(float(np.mean(sd <= thr)))
        kr_list.append(float(np.mean(~acc)))
        wn_list.append(float(np.mean(acc & (~ok))))
    res = {
        "threshold": round(thr, 6),
        "strangers_accepted_mean": round(float(np.mean(sa_list)), 6),
        "known_rejected_mean": round(float(np.mean(kr_list)), 6),
        "known_rejected_std": round(float(np.std(kr_list, ddof=1)), 6),
        "wrong_name_mean": round(float(np.mean(wn_list)), 6),
        "wrong_name_std": round(float(np.std(wn_list, ddof=1)), 6),
    }
    print(
        f"[E2+_max_pool     ] thr={thr:.4f} SA={res['strangers_accepted_mean']*100:.2f}% "
        f"KR={res['known_rejected_mean']*100:.2f}%+/-{res['known_rejected_std']*100:.2f}% "
        f"WN={res['wrong_name_mean']*100:.2f}%"
    )
    return res


def eval_per_camera_pair(
    dmat: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    threshold: float = 0.4340,
) -> dict:
    """E8: Per camera-pair (query_cam -> gallery_cam) Rank-1, mAP, and known_rejected."""
    unique_cams = sorted({int(c) for c in cams})
    pair_stats: Dict[str, dict] = {}
    for qc in unique_cams:
        q_idxs = np.flatnonzero(cams == qc)
        for gc in unique_cams:
            if qc == gc:
                continue
            g_idxs = np.flatnonzero(cams == gc)
            r1_hits = 0
            rej = 0
            aps: List[float] = []
            for qi in q_idxs:
                qp = pids[qi]
                vp = pids[g_idxs]
                vd = dmat[qi, g_idxs]
                matches = (vp == qp).astype(np.int32)
                n_rel = int(matches.sum())
                if n_rel == 0:
                    continue
                order = np.argsort(vd, kind="stable")
                ranked = matches[order]
                if ranked[0] == 1:
                    r1_hits += 1
                if float(vd[order[0]]) > threshold:
                    rej += 1
                ranks = np.flatnonzero(ranked) + 1
                aps.append(float((np.arange(1, n_rel + 1, dtype=np.float64) / ranks).mean()))
            if not aps:
                continue
            n = len(aps)
            key = f"c{qc}->c{gc}"
            pair_stats[key] = {
                "n_queries": n,
                "rank1": round(r1_hits / n, 4),
                "mAP": round(float(np.mean(aps)), 4),
                "known_rejected": round(rej / n, 4),
            }
    # Print weakest 5 camera pairs by known_rejected
    worst = sorted(pair_stats.items(), key=lambda kv: -kv[1]["known_rejected"])[:5]
    print("\n=== E8: Worst 5 Camera Pairs (by known_rejected @ thr=0.4340) ===")
    for k, v in worst:
        print(f"  {k}: n={v['n_queries']:3d} | R1={v['rank1']*100:5.2f}% | mAP={v['mAP']*100:5.2f}% | KR={v['known_rejected']*100:5.2f}%")
    return pair_stats


def eval_ttr_ftr_curve(
    dmat: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    out_plot: Path,
    n_enrolled: int = 100,
    n_strangers: int = 50,
    enroll_per_id: int = 3,
    num_partitions: int = 20,
    seed: int = 42,
) -> dict:
    """E9: Open-world TTR vs FTR curve (set & individual) at 0.1, 1, 5, 10, 20, 30% FTR."""
    by_pid = {p: np.flatnonzero(pids == p) for p in sorted({int(x) for x in pids if x > 0})}
    all_pids = sorted(by_pid.keys())
    rng = np.random.default_rng(seed)

    kd_all, ok_all, sd_all = [], [], []
    for _ in range(num_partitions):
        perm = rng.permutation(all_pids)
        enrolled_pids = [int(p) for p in perm[:n_enrolled]]
        stranger_pids = [int(p) for p in perm[n_enrolled : n_enrolled + n_strangers]]
        enrolled_idx, known_q = [], []
        for pid in enrolled_pids:
            idxs = by_pid[pid].copy()
            rng.shuffle(idxs)
            k = min(enroll_per_id, len(idxs))
            enrolled_idx.extend(int(i) for i in idxs[:k])
            known_q.extend(int(i) for i in idxs[k:])
        stranger_q = [int(i) for pid in stranger_pids for i in by_pid[pid]]

        e_idx = np.asarray(enrolled_idx, dtype=np.int64)
        e_pids, e_cams = pids[e_idx], cams[e_idx]
        for qi in known_q:
            qp, qc = int(pids[qi]), int(cams[qi])
            valid = e_cams != qc
            if not np.any(valid & (e_pids == qp)):
                continue
            d = dmat[qi, e_idx[valid]]
            pos = int(np.argmin(d))
            kd_all.append(float(d[pos]))
            ok_all.append(bool(e_pids[valid][pos] == qp))
        for qi in stranger_q:
            valid = e_cams != cams[qi]
            if not np.any(valid):
                continue
            sd_all.append(float(np.min(dmat[qi, e_idx[valid]])))

    kd = np.asarray(kd_all, dtype=np.float64)
    ok = np.asarray(ok_all, dtype=bool)
    sd = np.asarray(sd_all, dtype=np.float64)

    ftrs = [0.001, 0.01, 0.05, 0.10, 0.20, 0.30]
    rows = []
    print(f"\n=== E9: Open-World TTR vs FTR (pooled {len(sd)} stranger / {len(kd)} known queries) ===")
    for f in ftrs:
        thr = float(np.quantile(sd, f))
        acc = kd <= thr
        set_ttr = float(np.mean(acc))
        ind_ttr = float(np.mean(acc & ok))
        fa_count = int(np.sum(sd <= thr))
        flag = " [LOW_COUNT]" if fa_count < 30 else ""
        rows.append({
            "target_ftr": f,
            "threshold": round(thr, 6),
            "stranger_false_accepts": fa_count,
            "set_ttr": round(set_ttr, 6),
            "individual_ttr": round(ind_ttr, 6),
            "low_count_flag": fa_count < 30,
        })
        print(f"  FTR={f*100:5.1f}% | thr={thr:.4f} | FA={fa_count:4d}{flag} | Set TTR={set_ttr*100:5.2f}% | Ind TTR={ind_ttr*100:5.2f}%")

    # Save curve plot
    dense_f = np.logspace(-3, np.log10(0.35), 80)
    set_curve, ind_curve = [], []
    for f in dense_f:
        thr = float(np.quantile(sd, float(f)))
        acc = kd <= thr
        set_curve.append(float(np.mean(acc)) * 100.0)
        ind_curve.append(float(np.mean(acc & ok)) * 100.0)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(dense_f * 100, set_curve, label="Set TTR (100 - known rejected)", linewidth=2.2)
    ax.plot(dense_f * 100, ind_curve, label="Individual TTR (correct ID)", linewidth=2.0, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("False Target Rate / Strangers Accepted (%) [log scale]")
    ax.set_ylabel("True Target Rate (%)")
    ax.set_title("Open-World TTR vs FTR Curve (Validation, 20 partitions)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=150)
    return {"num_stranger_queries": int(len(sd)), "num_known_queries": int(len(kd)), "table": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/osnet_x1_0_s42_best.pt"))
    parser.add_argument("--out-json", type=Path, default=Path("training/logs/exp_part2_results.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("training/logs/val_ttr_ftr_curve.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = get_dataset_dir()
    train_s, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    val_s = filter_by_pids(train_s, load_id_list(Path("splits/val_ids.txt")))
    paths = [s.path for s in val_s]
    pids = np.array([s.pid for s in val_s], dtype=np.int64)
    cams = np.array([s.camid for s in val_s], dtype=np.int64)

    feats, _ = extract_features_torch(args.checkpoint, paths, device)
    dmat = cosine_distance_matrix(feats, feats)

    e2p = eval_max_pool_prototype(feats, pids, cams)
    e8 = eval_per_camera_pair(dmat, pids, cams, threshold=0.4340)
    e9 = eval_ttr_ftr_curve(dmat, pids, cams, out_plot=args.out_plot)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"E2_plus_max_pool": e2p, "E8_camera_pairs": e8, "E9_ttr_ftr": e9}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Part 2 results -> {args.out_json}")


if __name__ == "__main__":
    main()
