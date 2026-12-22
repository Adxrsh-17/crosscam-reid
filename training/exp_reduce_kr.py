"""Experiments on feat/reduce-known-rejected (VALIDATION ONLY).

Implements and evaluates ideas from Gunther et al. (CVPRW 2017, "Toward Open-Set Face
Recognition") on top of the frozen OSNet x1.0 (epoch 60) 512-d embeddings:
  1. Combined Prototype Averaging + Margin Rule (E2_prototype + E4_margin).
  2. Lightweight Extreme Value Machine (EVM) with Weibull probability of sample
     inclusion (PSI), using the 601 training IDs as known-unknown impostors.
     Compares s_avg (Eq. 16) vs s_max (Eq. 15) across alpha in {0.5, 0.6, 0.7, 0.8}
     and tail size tau in {100, 250, 500}.
  3. Best EVM + margin check.

Never touches official query/ or bounding_box_test/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
from scipy.stats import weibull_min

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import (
    build_val_query_gallery_indices,
    cosine_distance_matrix,
    l2_normalize,
)
from training.experiments import (
    closed_set_r1_r5_map,
    extract_cpu_ms_per_query,
    extract_features_torch,
    preprocess_pil_img,
)

# Checkpoints / paths (frozen model, never modified)
CKPT_PATH = Path("checkpoints/osnet_x1_0_s42_best.pt")
ONNX_PATH = Path("model_service/model.onnx")
OUT_JSON = Path("training/logs/exp_reduce_kr_results.json")

N_ENROLLED = 100
N_STRANGERS = 50
ENROLL_PER_ID = 3
NUM_PARTITIONS = 20
SEED = 42


def fit_weibull_tail(distances: np.ndarray, tau: int) -> Tuple[float, float]:
    """Fit 2-parameter Weibull (shape kappa, scale lambda) on smallest `tau` positive distances.

    Matches Gunther et al. (2017) Eqs. 12-14 with floc=0.
    Uses fast Newton-Raphson MLE on the shape parameter k (falls back to scipy if needed).
    """
    if distances.size > tau:
        tail = np.partition(distances, tau - 1)[:tau]
    else:
        tail = distances
    tail = np.clip(tail.astype(np.float64), 1e-6, None)

    # Fast exact 2-param Weibull MLE (solve dL/dk = 0 via Newton steps)
    log_x = np.log(tail)
    mean_log_x = float(np.mean(log_x))
    k = 1.5
    ok = False
    for _ in range(15):
        xk = tail ** k
        sum_xk = float(np.sum(xk))
        if sum_xk <= 0 or not np.isfinite(sum_xk):
            break
        sum_xk_log = float(np.sum(xk * log_x))
        sum_xk_log2 = float(np.sum(xk * log_x * log_x))
        inv_k = 1.0 / k
        ratio = sum_xk_log / sum_xk
        g = inv_k + mean_log_x - ratio
        dg = -(inv_k * inv_k) - (sum_xk_log2 / sum_xk - ratio * ratio)
        if abs(dg) < 1e-12 or not np.isfinite(dg):
            break
        step = g / dg
        k_new = k - step
        if not np.isfinite(k_new) or k_new <= 0.05 or k_new > 100.0:
            break
        if abs(k_new - k) < 1e-6:
            k = k_new
            ok = True
            break
        k = k_new

    if ok:
        lam = float((np.mean(tail ** k)) ** (1.0 / k))
        if np.isfinite(lam) and lam > 1e-6:
            return float(k), lam

    # Safe fallback to scipy.stats.weibull_min
    c, _loc, scale = weibull_min.fit(tail, floc=0)
    return float(c), max(float(scale), 1e-6)


def weibull_psi(dist: np.ndarray | float, kappa: float, lam: float) -> np.ndarray | float:
    """Probability of Sample Inclusion (Eq. 11): exp(-(d / lambda)^kappa)."""
    d = np.clip(np.asarray(dist, dtype=np.float64), 0.0, None)
    # Clip exponent for numerical safety
    z = np.clip((d / lam) ** kappa, 0.0, 700.0)
    return np.exp(-z)


def build_partitions(
    pids: np.ndarray,
    n_enrolled: int = N_ENROLLED,
    n_strangers: int = N_STRANGERS,
    enroll_per_id: int = ENROLL_PER_ID,
    num_partitions: int = NUM_PARTITIONS,
    seed: int = SEED,
) -> List[Tuple[Dict[int, np.ndarray], List[int], List[int]]]:
    """Generate the EXACT same 20 partitions used by training/experiments.py."""
    by_pid = {p: np.flatnonzero(pids == p) for p in sorted({int(x) for x in pids if x > 0})}
    all_pids = sorted(by_pid.keys())
    rng = np.random.default_rng(seed)

    parts = []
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
        parts.append((enrolled_by_pid, known_q, stranger_q))
    return parts


def summarize_distance_experiment(
    exp_id: str,
    desc: str,
    part_kd: List[np.ndarray],
    part_ok: List[np.ndarray],
    part_sd: List[np.ndarray],
    part_kgap: List[np.ndarray],
    part_sgap: List[np.ndarray],
    r1: float,
    r5: float,
    mAP: float,
    cpu_ms: float,
    margin: float = 0.0,
    higher_is_better: bool = False,
) -> dict:
    """Calibrate threshold at 5% FAR (FPIR=0.05) across 20 partitions and summarize."""
    pool_sd = np.concatenate(part_sd)
    pool_sgap = np.concatenate(part_sgap)

    def find_thr(target_fpir: float) -> float:
        if higher_is_better:
            # Accept if score >= thr AND gap >= margin
            if margin <= 0.0:
                return float(np.quantile(pool_sd, 1.0 - target_fpir))
            eligible = pool_sd[pool_sgap >= margin]
            if len(eligible) == 0:
                return 2.0
            frac = target_fpir * len(pool_sd) / len(eligible)
            if frac >= 1.0:
                return 0.0
            return float(np.quantile(eligible, 1.0 - frac))
        else:
            # Accept if dist <= thr AND gap >= margin
            if margin <= 0.0:
                return float(np.quantile(pool_sd, target_fpir))
            eligible = pool_sd[pool_sgap >= margin]
            if len(eligible) == 0:
                return 2.0
            frac = target_fpir * len(pool_sd) / len(eligible)
            if frac >= 1.0:
                return 2.0
            return float(np.quantile(eligible, frac))

    thr = find_thr(0.05)
    sa_list, kr_list, wn_list, tpir_list = [], [], [], []
    for kd, ok, sd, kgap, sgap in zip(part_kd, part_ok, part_sd, part_kgap, part_sgap):
        if higher_is_better:
            k_acc = (kd >= thr) & (kgap >= margin)
            s_acc = (sd >= thr) & (sgap >= margin)
        else:
            k_acc = (kd <= thr) & (kgap >= margin)
            s_acc = (sd <= thr) & (sgap >= margin)
        sa_list.append(float(np.mean(s_acc)))
        kr_list.append(float(np.mean(~k_acc)))
        wn_list.append(float(np.mean(k_acc & (~ok))))
        tpir_list.append(float(np.mean(k_acc & ok)))

    # Also compute TPIR at 1% and 10% FAR for completeness
    tpirs = {}
    for fp in (0.01, 0.05, 0.10):
        t_fp = find_thr(fp)
        tp_l = []
        for kd, ok, kgap in zip(part_kd, part_ok, part_kgap):
            acc = ((kd >= t_fp) if higher_is_better else (kd <= t_fp)) & (kgap >= margin)
            tp_l.append(float(np.mean(acc & ok)))
        tpirs[f"{int(fp * 100)}%"] = round(float(np.mean(tp_l)), 6)

    res = {
        "id": exp_id,
        "desc": desc,
        "score_direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "rank1": round(r1, 6),
        "rank5": round(r5, 6),
        "mAP": round(mAP, 6),
        "threshold_5pct": round(thr, 6),
        "strangers_accepted_mean": round(float(np.mean(sa_list)), 6),
        "known_rejected_mean": round(float(np.mean(kr_list)), 6),
        "known_rejected_std": round(float(np.std(kr_list, ddof=1)), 6),
        "wrong_name_mean": round(float(np.mean(wn_list)), 6),
        "wrong_name_std": round(float(np.std(wn_list, ddof=1)), 6),
        "tpir_at_far": tpirs,
        "cpu_ms_per_query": round(cpu_ms, 2),
    }
    print(
        f"[{exp_id:24s}] R1={r1*100:5.2f}% mAP={mAP*100:5.2f}% | "
        f"thr={thr:.4f} SA={res['strangers_accepted_mean']*100:4.2f}% "
        f"KR={res['known_rejected_mean']*100:5.2f}%+/-{res['known_rejected_std']*100:4.2f}% "
        f"WN={res['wrong_name_mean']*100:4.2f}% | "
        f"TPIR@1/5/10={tpirs['1%']*100:.1f}/{tpirs['5%']*100:.1f}/{tpirs['10%']*100:.1f}% | "
        f"cpu={cpu_ms:.1f}ms",
        flush=True,
    )
    return res


def eval_proto_or_min(
    dmat: np.ndarray,
    feats: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    parts,
    mode: str = "prototype",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Precompute per-partition best distance, correctness, and (d2-d1) margin."""
    part_kd, part_ok, part_sd, part_kgap, part_sgap = [], [], [], [], []
    for enrolled_by_pid, known_q, stranger_q in parts:
        # Cache cross-camera prototypes per (pid, q_cam) inside this partition
        proto_cache: Dict[Tuple[int, int], Tuple[int, np.ndarray]] = {}
        if mode == "prototype":
            unique_cams = sorted({int(c) for c in cams})
            for pid, eidxs in enrolled_by_pid.items():
                for qc in unique_cams:
                    ve = eidxs[cams[eidxs] != qc]
                    if len(ve) == 0:
                        continue
                    p = np.mean(feats[ve], axis=0)
                    p = p / max(float(np.linalg.norm(p)), 1e-12)
                    proto_cache[(pid, qc)] = (pid, p)

        def score_q(qi: int) -> Tuple[int, float, float]:
            qc = int(cams[qi])
            if mode == "prototype":
                q_vec = feats[qi]
                best_d, sec_d, best_pid = 999.0, 999.0, -1
                for pid in enrolled_by_pid:
                    entry = proto_cache.get((pid, qc))
                    if entry is None:
                        continue
                    d = float(1.0 - np.dot(q_vec, entry[1]))
                    if d < best_d:
                        sec_d = best_d
                        best_d = d
                        best_pid = pid
                    elif d < sec_d:
                        sec_d = d
                gap = (sec_d - best_d) if sec_d < 900.0 else 1.0
                return best_pid, best_d, gap
            else:
                best_d, sec_d, best_pid = 999.0, 999.0, -1
                for pid, eidxs in enrolled_by_pid.items():
                    ve = eidxs[cams[eidxs] != qc]
                    if len(ve) == 0:
                        continue
                    d = float(np.min(dmat[qi, ve]))
                    if d < best_d:
                        sec_d = best_d
                        best_d = d
                        best_pid = pid
                    elif d < sec_d:
                        sec_d = d
                gap = (sec_d - best_d) if sec_d < 900.0 else 1.0
                return best_pid, best_d, gap

        kd, ok, kgap = [], [], []
        for qi in known_q:
            qp, qc = int(pids[qi]), int(cams[qi])
            if not np.any(cams[enrolled_by_pid[qp]] != qc):
                continue
            bp, bd, gap = score_q(qi)
            kd.append(bd)
            ok.append(bp == qp)
            kgap.append(gap)

        sd, sgap = [], []
        for qi in stranger_q:
            bp, bd, gap = score_q(qi)
            if bp == -1:
                continue
            sd.append(bd)
            sgap.append(gap)

        part_kd.append(np.asarray(kd, dtype=np.float64))
        part_ok.append(np.asarray(ok, dtype=bool))
        part_sd.append(np.asarray(sd, dtype=np.float64))
        part_kgap.append(np.asarray(kgap, dtype=np.float64))
        part_sgap.append(np.asarray(sgap, dtype=np.float64))
    return part_kd, part_ok, part_sd, part_kgap, part_sgap


def eval_evm_smax(
    val_dmat: np.ndarray,
    val_train_dmat: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    parts,
    alpha: float,
    tau: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """EVM s_max (Eq. 15): fit Weibull per gallery image vs training-set impostors."""
    n_val = val_dmat.shape[0]
    kappas = np.empty(n_val, dtype=np.float64)
    lambdas = np.empty(n_val, dtype=np.float64)
    scaled_vt = alpha * np.clip(val_train_dmat.astype(np.float64), 0.0, None)
    for i in range(n_val):
        kappas[i], lambdas[i] = fit_weibull_tail(scaled_vt[i], tau)

    # PSI matrix: psi_mat[q, g] = Psi(G_g, P_q; kappa_g, lambda_g)
    d = np.clip(val_dmat.astype(np.float64), 0.0, None)
    z = np.clip((d / lambdas[None, :]) ** kappas[None, :], 0.0, 700.0)
    psi_mat = np.exp(-z)

    part_kd, part_ok, part_sd, part_kgap, part_sgap = [], [], [], [], []
    for enrolled_by_pid, known_q, stranger_q in parts:
        def score_q(qi: int) -> Tuple[int, float, float]:
            qc = int(cams[qi])
            best_s, sec_s, best_pid = -1.0, -1.0, -1
            for pid, eidxs in enrolled_by_pid.items():
                ve = eidxs[cams[eidxs] != qc]
                if len(ve) == 0:
                    continue
                s = float(np.max(psi_mat[qi, ve]))
                if s > best_s:
                    sec_s = best_s
                    best_s = s
                    best_pid = pid
                elif s > sec_s:
                    sec_s = s
            gap = (best_s - sec_s) if sec_s >= 0.0 else best_s
            return best_pid, best_s, gap

        kd, ok, kgap = [], [], []
        for qi in known_q:
            qp, qc = int(pids[qi]), int(cams[qi])
            if not np.any(cams[enrolled_by_pid[qp]] != qc):
                continue
            bp, bs, gap = score_q(qi)
            kd.append(bs)
            ok.append(bp == qp)
            kgap.append(gap)

        sd, sgap = [], []
        for qi in stranger_q:
            bp, bs, gap = score_q(qi)
            if bp == -1:
                continue
            sd.append(bs)
            sgap.append(gap)

        part_kd.append(np.asarray(kd, dtype=np.float64))
        part_ok.append(np.asarray(ok, dtype=bool))
        part_sd.append(np.asarray(sd, dtype=np.float64))
        part_kgap.append(np.asarray(kgap, dtype=np.float64))
        part_sgap.append(np.asarray(sgap, dtype=np.float64))
    return part_kd, part_ok, part_sd, part_kgap, part_sgap


def eval_evm_savg(
    val_feats: np.ndarray,
    train_feats: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    parts,
    alpha: float,
    tau: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """EVM s_avg (Eq. 16): average & L2-norm enrolled template, fit Weibull vs training impostors."""
    train_T = train_feats.astype(np.float32).T  # (D, N_train)
    unique_cams = sorted({int(c) for c in cams})
    part_kd, part_ok, part_sd, part_kgap, part_sgap = [], [], [], [], []

    # Cache Weibull params by sorted tuple of enrolled image indices across partitions!
    wb_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]] = {}

    for enrolled_by_pid, known_q, stranger_q in parts:
        # Build list of (pid, q_cam) prototypes for this partition
        proto_vecs_by_cam: Dict[int, List[np.ndarray]] = {c: [] for c in unique_cams}
        proto_pids_by_cam: Dict[int, List[int]] = {c: [] for c in unique_cams}
        proto_k_by_cam: Dict[int, List[float]] = {c: [] for c in unique_cams}
        proto_l_by_cam: Dict[int, List[float]] = {c: [] for c in unique_cams}

        for pid, eidxs in enrolled_by_pid.items():
            for qc in unique_cams:
                ve = eidxs[cams[eidxs] != qc]
                if len(ve) == 0:
                    continue
                key = tuple(sorted(int(x) for x in ve))
                cached = wb_cache.get(key)
                if cached is None:
                    p = np.mean(val_feats[list(key)], axis=0).astype(np.float32)
                    p = p / max(float(np.linalg.norm(p)), 1e-12)
                    dists_t = alpha * np.clip(1.0 - (p @ train_T), 0.0, None)
                    k, lam = fit_weibull_tail(dists_t, tau)
                    cached = (p, k, lam)
                    wb_cache[key] = cached
                proto_vecs_by_cam[qc].append(cached[0])
                proto_pids_by_cam[qc].append(pid)
                proto_k_by_cam[qc].append(cached[1])
                proto_l_by_cam[qc].append(cached[2])

        # Vectorize per camera
        cam_data = {}
        for qc in unique_cams:
            if not proto_vecs_by_cam[qc]:
                continue
            cam_data[qc] = (
                np.stack(proto_vecs_by_cam[qc], axis=0),  # (M, D)
                np.asarray(proto_pids_by_cam[qc], dtype=np.int64),
                np.asarray(proto_k_by_cam[qc], dtype=np.float64),
                np.asarray(proto_l_by_cam[qc], dtype=np.float64),
            )

        def score_batch(q_indices: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            n = len(q_indices)
            best_pid = np.full(n, -1, dtype=np.int64)
            best_s = np.full(n, -1.0, dtype=np.float64)
            gap = np.zeros(n, dtype=np.float64)
            q_arr = np.asarray(q_indices, dtype=np.int64)
            q_cams = cams[q_arr]
            for qc in unique_cams:
                if qc not in cam_data:
                    continue
                mask = q_cams == qc
                if not np.any(mask):
                    continue
                mat, p_ids, ks, ls = cam_data[qc]
                q_mat = val_feats[q_arr[mask]]  # (Nq, D)
                d = np.clip(1.0 - (q_mat @ mat.T), 0.0, None).astype(np.float64)
                z = np.clip((d / ls[None, :]) ** ks[None, :], 0.0, 700.0)
                psi = np.exp(-z)
                order = np.argsort(-psi, axis=1)
                top1 = order[:, 0]
                top2 = order[:, 1] if psi.shape[1] > 1 else top1
                s1 = psi[np.arange(psi.shape[0]), top1]
                s2 = psi[np.arange(psi.shape[0]), top2]
                best_pid[mask] = p_ids[top1]
                best_s[mask] = s1
                gap[mask] = s1 - s2
            return best_pid, best_s, gap

        # Filter known queries that have cross-cam enrolled image
        valid_kq = [
            qi for qi in known_q
            if np.any(cams[enrolled_by_pid[int(pids[qi])]] != int(cams[qi]))
        ]
        k_bp, k_bs, k_gap = score_batch(valid_kq)
        k_true = pids[np.asarray(valid_kq, dtype=np.int64)]
        part_kd.append(k_bs)
        part_ok.append(k_bp == k_true)
        part_kgap.append(k_gap)

        s_bp, s_bs, s_gap = score_batch(stranger_q)
        s_valid = s_bp != -1
        part_sd.append(s_bs[s_valid])
        part_sgap.append(s_gap[s_valid])

    return part_kd, part_ok, part_sd, part_kgap, part_sgap


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = get_dataset_dir()
    all_train, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    train_pids_list = load_id_list(Path("splits/train_ids.txt"))
    val_pids_list = load_id_list(Path("splits/val_ids.txt"))
    assert not (set(train_pids_list) & set(val_pids_list)), "Train/val leakage!"

    train_s = filter_by_pids(all_train, train_pids_list)
    val_s = filter_by_pids(all_train, val_pids_list)
    print(f"Train impostors: {len(train_s)} imgs ({len(train_pids_list)} IDs)")
    print(f"Validation set:  {len(val_s)} imgs ({len(val_pids_list)} IDs) | device={device}", flush=True)

    train_feats, _ = extract_features_torch(CKPT_PATH, [s.path for s in train_s], device)
    val_feats, _ = extract_features_torch(CKPT_PATH, [s.path for s in val_s], device)
    val_pids = np.array([s.pid for s in val_s], dtype=np.int64)
    val_cams = np.array([s.camid for s in val_s], dtype=np.int64)

    val_dmat = cosine_distance_matrix(val_feats, val_feats)
    val_train_dmat = cosine_distance_matrix(val_feats, train_feats)
    cpu_ms = extract_cpu_ms_per_query(ONNX_PATH, val_s[0].path, flip_avg=False)

    q_idx, g_idx = build_val_query_gallery_indices(val_pids.tolist(), val_cams.tolist(), seed=SEED)
    r1, r5, mAP = closed_set_r1_r5_map(
        val_dmat[np.ix_(q_idx, g_idx)],
        val_pids[q_idx], val_cams[q_idx], val_pids[g_idx], val_cams[g_idx],
    )

    parts = build_partitions(val_pids)
    results: List[dict] = []

    print("\n=== 1. Baseline & Prototype + Margin Combinations ===", flush=True)
    min_pack = eval_proto_or_min(val_dmat, val_feats, val_pids, val_cams, parts, mode="min")
    results.append(summarize_distance_experiment("E0_baseline", "Frozen min, k=3", *min_pack, r1, r5, mAP, cpu_ms, margin=0.0))
    results.append(summarize_distance_experiment("E4_margin_0.08", "Frozen min + margin 0.08", *min_pack, r1, r5, mAP, cpu_ms, margin=0.08))

    proto_pack = eval_proto_or_min(val_dmat, val_feats, val_pids, val_cams, parts, mode="prototype")
    results.append(summarize_distance_experiment("E2_prototype", "Avg + L2 norm prototype", *proto_pack, r1, r5, mAP, cpu_ms, margin=0.0))
    for m in (0.02, 0.05, 0.08, 0.12):
        results.append(summarize_distance_experiment(f"E2_proto_m{m:.2f}", f"Prototype + margin {m:.2f}", *proto_pack, r1, r5, mAP, cpu_ms, margin=m))

    print("\n=== 2. EVM (Weibull PSI) — s_max vs s_avg ===", flush=True)
    alphas = [0.5, 0.6, 0.7, 0.8]
    taus = [100, 250, 500]

    best_evm_smax = None
    for alpha in alphas:
        for tau in taus:
            pack = eval_evm_smax(val_dmat, val_train_dmat, val_pids, val_cams, parts, alpha=alpha, tau=tau)
            row = summarize_distance_experiment(
                f"EVM_max_a{alpha}_t{tau}",
                f"EVM s_max alpha={alpha}, tau={tau}",
                *pack, r1, r5, mAP, cpu_ms, margin=0.0, higher_is_better=True,
            )
            results.append(row)
            if best_evm_smax is None or row["known_rejected_mean"] < best_evm_smax["known_rejected_mean"]:
                best_evm_smax = row

    best_evm_savg = None
    best_evm_savg_pack = None
    for alpha in alphas:
        for tau in taus:
            pack = eval_evm_savg(val_feats, train_feats, val_pids, val_cams, parts, alpha=alpha, tau=tau)
            row = summarize_distance_experiment(
                f"EVM_avg_a{alpha}_t{tau}",
                f"EVM s_avg alpha={alpha}, tau={tau}",
                *pack, r1, r5, mAP, cpu_ms, margin=0.0, higher_is_better=True,
            )
            results.append(row)
            if best_evm_savg is None or row["known_rejected_mean"] < best_evm_savg["known_rejected_mean"]:
                best_evm_savg = row
                best_evm_savg_pack = pack

    print("\n=== 3. Best EVM (s_avg) + Margin ===", flush=True)
    assert best_evm_savg is not None and best_evm_savg_pack is not None
    for m in (0.02, 0.05, 0.08, 0.12):
        row = summarize_distance_experiment(
            f"BestEVMavg_m{m:.2f}",
            f"{best_evm_savg['id']} + PSI margin {m:.2f}",
            *best_evm_savg_pack, r1, r5, mAP, cpu_ms, margin=m, higher_is_better=True,
        )
        results.append(row)

    elapsed = time.perf_counter() - t_start
    payload = {
        "split": "validation_only (150 val IDs; 601 train IDs used strictly as EVM known-unknown impostors)",
        "elapsed_sec": round(elapsed, 2),
        "best_evm_smax": best_evm_smax,
        "best_evm_savg": best_evm_savg,
        "experiments": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s -> Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
