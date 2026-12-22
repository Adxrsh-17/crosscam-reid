"""POST-HOC official Market-1501 test evaluation of validation-selected methods.

IMPORTANT (Scientific Integrity):
  - Phase 5 (training/logs/final_test_results.json, tag `frozen-model`) remains the
    PRIMARY unbiased official test benchmark.
  - This script runs ONE frozen POST-HOC pass on query/ and bounding_box_test/ for
    inference-time methods chosen strictly on splits/val_ids.txt (150 IDs).
  - ZERO thresholds, hyperparameters, or seeds are tuned on test data.
  - Every threshold below is copied verbatim from validation logs:
      * E0_min_ref:            thr = 0.4340  (Phase 4 val_calibration.json)
      * E0_proto:              thr = 0.4407  (exp_reduce_kr_results.json)
      * E0_proto_m0.08:        thr = 0.4782, margin = 0.08  (exp_reduce_kr_results.json)
      * E0_asnorm_k50:         thr = 2.9755  (exp_openset_final_results.json)
      * E0_asnorm_k50_m0.8:    thr = 2.6396, margin = 0.8   (exp_openset_final_results.json)
      * E0_evm_avg_a0.8_m0.05: thr = 0.6316, margin = 0.05  (exp_reduce_kr_results.json)
  - Fixed Phase 5 seeds: [101, 102, 103, 104, 105]
  - Fixed Phase 5 gallery sizes: N in [25, 100, 600], 150 strangers, 3 enroll/ID.
  - 601 training IDs (splits/train_ids.txt) are used strictly as the AS-norm cohort
    and EVM known-unknown impostor bank. Never touches val or test for fitting.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from training.baseline_eval import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import cosine_distance_matrix, evaluate_closed_set, l2_normalize
from training.exp_reduce_kr import fit_weibull_tail
from training.final_test import (
    ENROLL_PER_ID,
    NUM_STRANGERS,
    PARTITION_SEEDS,
    TARGET_COUNTS,
    preprocess_pil,
    summarize_partitions,
)
from training.train import OSNetReID

CKPT_E0 = Path("checkpoints/osnet_x1_0_s42_best.pt")
ONNX_E0 = Path("model_service/model.onnx")
OUT_JSON = Path("training/logs/posthoc_official_test_results.json")

# Fixed validation-calibrated operating points (NEVER retuned on test)
FIXED_METHODS = [
    {"id": "E0_min_ref",            "mode": "min",      "thr": 0.4340, "margin": 0.0,  "hib": False, "desc": "Phase 5 frozen rule (sanity check)"},
    {"id": "E0_proto",              "mode": "proto",    "thr": 0.4407, "margin": 0.0,  "hib": False, "desc": "Prototype avg + L2-norm"},
    {"id": "E0_proto_m0.08",        "mode": "proto",    "thr": 0.4782, "margin": 0.08, "hib": False, "desc": "Prototype + margin (d2-d1 >= 0.08)"},
    {"id": "E0_asnorm_k50",         "mode": "asnorm",   "thr": 2.9755, "margin": 0.0,  "hib": True,  "desc": "AS-norm top-50 train imgs"},
    {"id": "E0_asnorm_k50_m0.8",    "mode": "asnorm",   "thr": 2.6396, "margin": 0.8,  "hib": True,  "desc": "AS-norm top-50 + margin 0.8 (val winner)"},
    {"id": "E0_evm_avg_a0.8_m0.05", "mode": "evm_savg", "thr": 0.6316, "margin": 0.05, "hib": True,  "desc": "EVM s_avg (a=0.8, tau=100) + margin 0.05"},
]

ASNORM_K = 50
EVM_ALPHA = 0.8
EVM_TAU = 100


@torch.no_grad()
def extract_torch_e0(ckpt_path: Path, paths: List[Path], device: torch.device, batch_size: int = 128) -> Tuple[np.ndarray, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    model = OSNetReID(num_classes=state["classifier.weight"].shape[0]).to(device)
    model.load_state_dict(state)
    model.eval()
    feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(paths), batch_size):
        batch = np.stack([preprocess_pil(p) for p in paths[start : start + batch_size]], axis=0)
        out = model(torch.from_numpy(batch).to(device))
        feats.append(out.float().cpu().numpy())
    return l2_normalize(np.concatenate(feats, axis=0)), time.perf_counter() - t0


def check_onnx_parity(onnx_path: Path, torch_feats: np.ndarray, paths: List[Path], n_check: int = 20) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cosines = []
    for i in range(min(n_check, len(paths))):
        x = np.expand_dims(preprocess_pil(paths[i]), axis=0)
        out = sess.run([out_name], {in_name: x})[0]
        v = l2_normalize(out.astype(np.float32))[0]
        cosines.append(float(np.dot(v, torch_feats[i])))
    return min(cosines)


def topk_cohort_stats(vecs: np.ndarray, cohort_T: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean & std of top-k cosine similarities against training cohort (batched)."""
    n = vecs.shape[0]
    mu = np.empty(n, dtype=np.float64)
    sd = np.empty(n, dtype=np.float64)
    step = 256
    for s in range(0, n, step):
        sims = vecs[s : s + step] @ cohort_T
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        tv = np.take_along_axis(sims, idx, axis=1)
        mu[s : s + step] = np.mean(tv, axis=1)
        sd[s : s + step] = np.maximum(np.std(tv, axis=1), 1e-4)
    return mu, sd


def eval_partition_method(
    method: dict,
    q_feats: np.ndarray,
    g_feats: np.ndarray,
    cohort_T: np.ndarray,
    q_mu: np.ndarray,
    q_sd: np.ndarray,
    q_pids: np.ndarray,
    q_cams: np.ndarray,
    g_pids: np.ndarray,
    g_cams: np.ndarray,
    enrolled_by_pid: Dict[int, np.ndarray],
    stranger_pids: set,
    wb_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]],
    g_stat_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]],
) -> Dict[str, float]:
    """Evaluate one fixed method on one Phase 5 seeded partition."""
    mode = method["mode"]
    thr = float(method["thr"])
    margin = float(method["margin"])
    hib = bool(method["hib"])
    enrolled_pids = list(enrolled_by_pid.keys())
    enrolled_set = set(enrolled_pids)

    # Precompute cross-camera templates per query camera inside this partition
    unique_cams = sorted({int(c) for c in q_cams})
    cam_templates = {}
    for qc in unique_cams:
        if mode == "min":
            g_idxs, p_ids = [], []
            for pid in enrolled_pids:
                ve = enrolled_by_pid[pid]
                ve = ve[g_cams[ve] != qc]
                if len(ve) == 0:
                    continue
                g_idxs.extend(int(x) for x in ve)
                p_ids.extend([pid] * len(ve))
            if g_idxs:
                cam_templates[qc] = (
                    g_feats[np.asarray(g_idxs, dtype=np.int64)],
                    np.asarray(p_ids, dtype=np.int64),
                    None,
                    None,
                )
        else:
            vecs, p_ids, a_arr, b_arr = [], [], [], []
            for pid in enrolled_pids:
                ve = enrolled_by_pid[pid]
                ve = ve[g_cams[ve] != qc]
                if len(ve) == 0:
                    continue
                key = tuple(sorted(int(x) for x in ve))
                if mode == "proto":
                    p = np.mean(g_feats[list(key)], axis=0).astype(np.float32)
                    p = p / max(float(np.linalg.norm(p)), 1e-12)
                    vecs.append(p)
                    p_ids.append(pid)
                elif mode == "asnorm":
                    cached = g_stat_cache.get(key)
                    if cached is None:
                        p = np.mean(g_feats[list(key)], axis=0).astype(np.float32)
                        p = p / max(float(np.linalg.norm(p)), 1e-12)
                        sims_c = p @ cohort_T
                        tv = np.partition(sims_c, -ASNORM_K)[-ASNORM_K:]
                        cached = (p, float(np.mean(tv)), max(float(np.std(tv)), 1e-4))
                        g_stat_cache[key] = cached
                    vecs.append(cached[0])
                    p_ids.append(pid)
                    a_arr.append(cached[1])
                    b_arr.append(cached[2])
                elif mode == "evm_savg":
                    cached = wb_cache.get(key)
                    if cached is None:
                        p = np.mean(g_feats[list(key)], axis=0).astype(np.float32)
                        p = p / max(float(np.linalg.norm(p)), 1e-12)
                        dt = EVM_ALPHA * np.clip(1.0 - (p @ cohort_T), 0.0, None)
                        k_w, l_w = fit_weibull_tail(dt, EVM_TAU)
                        cached = (p, k_w, l_w)
                        wb_cache[key] = cached
                    vecs.append(cached[0])
                    p_ids.append(pid)
                    a_arr.append(cached[1])
                    b_arr.append(cached[2])
            if vecs:
                cam_templates[qc] = (
                    np.stack(vecs, axis=0),
                    np.asarray(p_ids, dtype=np.int64),
                    np.asarray(a_arr, dtype=np.float64) if a_arr else None,
                    np.asarray(b_arr, dtype=np.float64) if b_arr else None,
                )

    stranger_total = stranger_acc = 0
    known_total = known_rej = wrong_name = 0

    for qc in unique_cams:
        if qc not in cam_templates:
            continue
        mat, p_ids, par_a, par_b = cam_templates[qc]
        q_mask = (q_cams == qc)
        q_idx = np.flatnonzero(q_mask)
        if len(q_idx) == 0:
            continue
        # Filter to enrolled or stranger queries only
        qp_all = q_pids[q_idx]
        keep = np.array([int(p) in enrolled_set or int(p) in stranger_pids for p in qp_all], dtype=bool)
        if not np.any(keep):
            continue
        q_idx = q_idx[keep]
        qp_all = q_pids[q_idx]

        # Compute scores matrix (Nq, M)
        raw_sim = (q_feats[q_idx] @ mat.T).astype(np.float64)
        if mode == "min":
            # Aggregate min cosine distance per unique enrolled PID
            dists = 1.0 - raw_sim
            uniq_p = np.unique(p_ids)
            pid_scores = np.empty((len(q_idx), len(uniq_p)), dtype=np.float64)
            for j, up in enumerate(uniq_p):
                pid_scores[:, j] = np.min(dists[:, p_ids == up], axis=1)
            order = np.argsort(pid_scores, axis=1)
            top1 = order[:, 0]
            top2 = order[:, 1] if pid_scores.shape[1] > 1 else top1
            s1 = pid_scores[np.arange(len(q_idx)), top1]
            s2 = pid_scores[np.arange(len(q_idx)), top2]
            gap = s2 - s1
            best_pid = uniq_p[top1]
            avail_pids = set(int(x) for x in uniq_p)
        else:
            if mode == "proto":
                sc = 1.0 - raw_sim
                order = np.argsort(sc, axis=1)
            elif mode == "asnorm":
                assert par_a is not None and par_b is not None
                z = (raw_sim - par_a[None, :]) / par_b[None, :]
                t = (raw_sim - q_mu[q_idx, None]) / q_sd[q_idx, None]
                sc = 0.5 * (z + t)
                order = np.argsort(-sc, axis=1)
            elif mode == "evm_savg":
                assert par_a is not None and par_b is not None
                d = np.clip(1.0 - raw_sim, 0.0, None)
                z = np.clip((d / par_b[None, :]) ** par_a[None, :], 0.0, 700.0)
                sc = np.exp(-z)
                order = np.argsort(-sc, axis=1)
            else:
                raise ValueError(mode)
            top1 = order[:, 0]
            top2 = order[:, 1] if sc.shape[1] > 1 else top1
            s1 = sc[np.arange(len(q_idx)), top1]
            s2 = sc[np.arange(len(q_idx)), top2]
            gap = (s1 - s2) if hib else (s2 - s1)
            best_pid = p_ids[top1]
            avail_pids = set(int(x) for x in p_ids)

        accept = ((s1 >= thr) if hib else (s1 <= thr)) & (gap >= margin)
        for i in range(len(q_idx)):
            qp = int(qp_all[i])
            if qp in stranger_pids:
                stranger_total += 1
                if accept[i]:
                    stranger_acc += 1
            else:
                if qp not in avail_pids:
                    continue
                known_total += 1
                if not accept[i]:
                    known_rej += 1
                elif int(best_pid[i]) != qp:
                    wrong_name += 1

    return {
        "n_enrolled": len(enrolled_pids),
        "n_strangers": len(stranger_pids),
        "strangers_accepted": stranger_acc / max(1, stranger_total),
        "known_rejected": known_rej / max(1, known_total),
        "wrong_name": wrong_name / max(1, known_total),
        "stranger_queries": stranger_total,
        "known_queries": known_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-posthoc-test", action="store_true", help="Explicitly run single frozen post-hoc test pass.")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = parser.parse_args()
    if not args.confirm_posthoc_test:
        raise SystemExit("Refusing to touch official test sets without --confirm-posthoc-test.")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = get_dataset_dir()

    # Load 601 training IDs strictly for AS-norm cohort & EVM impostor bank
    all_train, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    train_pids_list = load_id_list(Path("splits/train_ids.txt"))
    train_s = filter_by_pids(all_train, train_pids_list)

    # Load official test sets (exact Phase 5 filtering)
    q_samples, q_drop, q_unm = load_folder(root / "query", keep_distractors=False)
    g_samples, g_drop, g_unm = load_folder(root / "bounding_box_test", keep_distractors=True)
    n_distractors = sum(1 for s in g_samples if s.pid == 0)

    q_pids = np.array([s.pid for s in q_samples], dtype=np.int64)
    q_cams = np.array([s.camid for s in q_samples], dtype=np.int64)
    g_pids = np.array([s.pid for s in g_samples], dtype=np.int64)
    g_cams = np.array([s.camid for s in g_samples], dtype=np.int64)

    eligible_test_pids = sorted({int(p) for p in g_pids if p > 0} & {int(p) for p in q_pids if p > 0})
    assert 0 not in eligible_test_pids and -1 not in eligible_test_pids
    assert len(eligible_test_pids) == 750, f"Expected 750 eligible test IDs, got {len(eligible_test_pids)}"
    # Sanity check zero ID overlap with train_ids
    assert not (set(train_pids_list) & set(eligible_test_pids)), "Train/test ID leakage!"

    print(
        f"POST-HOC TEST | device={device} | cohort_train={len(train_s)} ({len(train_pids_list)} IDs) | "
        f"query={len(q_samples)} | gallery={len(g_samples)} (0000={n_distractors}, drop={g_drop}) | "
        f"eligible_pids={len(eligible_test_pids)}",
        flush=True,
    )

    tr_feats, _ = extract_torch_e0(CKPT_E0, [s.path for s in train_s], device)
    q_feats, qt = extract_torch_e0(CKPT_E0, [s.path for s in q_samples], device)
    g_feats, gt = extract_torch_e0(CKPT_E0, [s.path for s in g_samples], device)

    min_cos = check_onnx_parity(ONNX_E0, q_feats, [s.path for s in q_samples], n_check=20)
    print(f"ONNX vs PyTorch parity check (20 query crops): min_cosine={min_cos:.6f}", flush=True)
    assert min_cos >= 0.9999, f"ONNX parity too low: {min_cos}"

    # Verify closed-set matches Phase 5
    dmat_closed = cosine_distance_matrix(q_feats, g_feats)
    closed = evaluate_closed_set(dmat_closed, q_pids, q_cams, g_pids, g_cams)
    print(f"Closed-set TEST (sanity vs Phase 5 89.43%/75.75%): Rank-1={closed.rank1*100:.2f}%, mAP={closed.mAP*100:.2f}%", flush=True)

    # Precompute query-side AS-norm cohort stats once
    cohort_T = tr_feats.astype(np.float32).T
    q_mu, q_sd = topk_cohort_stats(q_feats, cohort_T, ASNORM_K)

    # Build gallery pid -> index list once
    by_pid: Dict[int, List[int]] = {}
    for idx, pid in enumerate(g_pids):
        if pid > 0:
            by_pid.setdefault(int(pid), []).append(idx)

    # Precompute the EXACT Phase 5 partitions for each N and seed
    partitions_by_n: Dict[int, List[Tuple[int, Dict[int, np.ndarray], set]]] = {}
    for n_targets in TARGET_COUNTS:
        plist = []
        for seed in PARTITION_SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(eligible_test_pids)
            enrolled_pids = [int(p) for p in perm[:n_targets]]
            stranger_pids = set(int(p) for p in perm[n_targets : n_targets + NUM_STRANGERS])
            enrolled_by_pid: Dict[int, np.ndarray] = {}
            for pid in enrolled_pids:
                idxs = list(by_pid[pid])
                rng.shuffle(idxs)
                enrolled_by_pid[pid] = np.asarray(idxs[: min(ENROLL_PER_ID, len(idxs))], dtype=np.int64)
            plist.append((seed, enrolled_by_pid, stranger_pids))
        partitions_by_n[n_targets] = plist

    wb_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]] = {}
    g_stat_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]] = {}

    method_results: Dict[str, dict] = {}
    for method in FIXED_METHODS:
        mid = method["id"]
        print(f"\n--- {mid} (thr={method['thr']}, margin={method['margin']}) ---", flush=True)
        by_n = {}
        for n_targets in TARGET_COUNTS:
            rows = []
            for seed, enrolled_by_pid, stranger_pids in partitions_by_n[n_targets]:
                m = eval_partition_method(
                    method, q_feats, g_feats, cohort_T, q_mu, q_sd,
                    q_pids, q_cams, g_pids, g_cams,
                    enrolled_by_pid, stranger_pids, wb_cache, g_stat_cache,
                )
                m["seed"] = seed
                rows.append(m)
            summ = summarize_partitions(rows)
            by_n[str(n_targets)] = {"summary": summ, "partitions": rows}
            print(
                f"  N={n_targets:3d}: "
                f"SA={summ['strangers_accepted']['mean']*100:5.2f}%+/-{summ['strangers_accepted']['std']*100:4.2f}% | "
                f"KR={summ['known_rejected']['mean']*100:5.2f}%+/-{summ['known_rejected']['std']*100:4.2f}% | "
                f"WN={summ['wrong_name']['mean']*100:4.2f}%+/-{summ['wrong_name']['std']*100:4.2f}%",
                flush=True,
            )
        method_results[mid] = {
            "desc": method["desc"],
            "mode": method["mode"],
            "frozen_threshold": method["thr"],
            "frozen_margin": method["margin"],
            "score_direction": "higher_is_better" if method["hib"] else "lower_is_better",
            "open_set_by_targets": by_n,
        }

    elapsed = time.perf_counter() - t0
    payload = {
        "post_hoc": True,
        "note": (
            "POST-HOC evaluation only. Primary unbiased official test result remains Phase 5 "
            "(training/logs/final_test_results.json, tag frozen-model). Thresholds were chosen strictly "
            "on splits/val_ids.txt and NEVER retuned on test."
        ),
        "elapsed_sec": round(elapsed, 2),
        "onnx_vs_torch_min_cosine": round(min_cos, 6),
        "partition_seeds": PARTITION_SEEDS,
        "target_counts": TARGET_COUNTS,
        "enroll_per_id": ENROLL_PER_ID,
        "num_strangers": NUM_STRANGERS,
        "cohort_images": len(train_s),
        "cohort_ids": len(train_pids_list),
        "query_images": len(q_samples),
        "gallery_images_incl_0000": len(g_samples),
        "distractors_0000": n_distractors,
        "closed_set_test": {
            "rank1": round(closed.rank1, 6),
            "mAP": round(closed.mAP, 6),
            "valid_queries": closed.num_valid_queries,
        },
        "methods": method_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s -> Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
