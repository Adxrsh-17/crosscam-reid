"""Final open-set optimization & OpenSet.pdf (X-ICE) benchmark — VALIDATION ONLY.

Never touches official query/ or bounding_box_test/.
Uses splits/train_ids.txt (601 IDs) strictly as training/impostor bank/cohort/hasher fit,
and evaluates strictly on splits/val_ids.txt (150 IDs, 20 seeded partitions, 5% FAR).

Experiments:
  A. E0 (frozen OSNet x1.0 ep60) boundary & score-normalization tests:
       - EVM s_avg extended grid: alpha in {0.8, 0.9, 1.0, 1.2, 1.5, 2.0}, tau in {30, 50, 100}
       - Cohort Z-norm (gallery-side), T-norm (query-side), and AS-norm (symmetric)
         using the 601 training IDs (both image-level top-K and ID-prototype top-K)
       - Per-camera mean centering & global mean centering (OpenSet.pdf Sec. III-B / VCD)
  B. Already-trained Stage-2 checkpoints (ZERO retraining):
       - E6_moderate_pos (min, prototype, proto+margin, AS-norm, EVM s_avg, EVM s_avg+margin)
       - E0 + E6 feature concat (1024-d, 2x CPU disclosed)
       - E0 + E6 + E7 feature concat (1536-d, 3x CPU disclosed)
       - Clean vs corrupted val (gamma=2.0, 0.4x) summary for E0, E6, E7, E0+E6, E0+E6+E7
  C. Split-half out-of-fold generalization check (75 val IDs -> 75 disjoint val IDs)
  D. OpenSet.pdf (Zhu et al., IEEE TIP 2018) benchmark:
       - Set Verification (SV) & Individual Verification (IV) TTR@1/5/10% (Eq. 42)
       - LSH (64/128/256b), ITQ (64/128/256b), and simplified X-ICE(reg) (256b + continuous)
       - Packed uint64 XOR+popcount Hamming search latency vs float32 cosine (N=2,386 & N=100,000)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import (
    build_val_query_gallery_indices,
    cosine_distance_matrix,
    l2_normalize,
)
from training.exp_reduce_kr import (
    ENROLL_PER_ID,
    N_ENROLLED,
    N_STRANGERS,
    NUM_PARTITIONS,
    SEED,
    build_partitions,
    eval_evm_savg,
    eval_proto_or_min,
    fit_weibull_tail,
    summarize_distance_experiment,
)
from training.experiments import (
    closed_set_r1_r5_map,
    extract_cpu_ms_per_query,
    extract_features_torch,
)

CKPT_E0 = Path("checkpoints/osnet_x1_0_s42_best.pt")
CKPT_E6 = Path("checkpoints/E6_moderate_pos_best.pt")
CKPT_E7 = Path("checkpoints/E7_domain_aug_best.pt")
ONNX_E0 = Path("model_service/model.onnx")
OUT_JSON = Path("training/logs/exp_openset_final_results.json")

# Precomputed popcount lookup for uint8 values (for fast packed Hamming distance)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def build_id_prototypes(feats: np.ndarray, pids: np.ndarray) -> np.ndarray:
    """Compute one L2-normalized centroid per unique positive ID."""
    protos = []
    for p in sorted({int(x) for x in pids if x > 0}):
        v = np.mean(feats[pids == p], axis=0)
        n = float(np.linalg.norm(v))
        protos.append(v / max(n, 1e-12))
    return np.stack(protos, axis=0).astype(np.float32)


def camera_center(
    train_feats: np.ndarray,
    train_cams: np.ndarray,
    val_feats: np.ndarray,
    val_cams: np.ndarray,
    per_camera: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Center features using training means ONLY, then L2-normalize."""
    tr_out = np.empty_like(train_feats, dtype=np.float32)
    va_out = np.empty_like(val_feats, dtype=np.float32)
    global_mean = np.mean(train_feats, axis=0, keepdims=True)
    if not per_camera:
        return l2_normalize(train_feats - global_mean), l2_normalize(val_feats - global_mean)
    for c in sorted({int(x) for x in np.concatenate([train_cams, val_cams])}):
        tm = train_cams == c
        vm = val_cams == c
        mu = np.mean(train_feats[tm], axis=0, keepdims=True) if np.any(tm) else global_mean
        if np.any(tm):
            tr_out[tm] = train_feats[tm] - mu
        if np.any(vm):
            va_out[vm] = val_feats[vm] - mu
    return l2_normalize(tr_out), l2_normalize(va_out)


def _topk_stats(vecs: np.ndarray, cohort: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and std of top-k highest cosine similarities against cohort."""
    sims = vecs @ cohort.T  # (N, C)
    if top_k < cohort.shape[0]:
        idx = np.argpartition(-sims, top_k, axis=1)[:, :top_k]
        top_vals = np.take_along_axis(sims, idx, axis=1)
    else:
        top_vals = sims
    mu = np.mean(top_vals, axis=1).astype(np.float64)
    sd = np.maximum(np.std(top_vals, axis=1), 1e-4).astype(np.float64)
    return mu, sd


def eval_asnorm(
    val_feats: np.ndarray,
    cohort: np.ndarray,
    pids: np.ndarray,
    cams: np.ndarray,
    parts,
    mode: str = "asnorm",
    top_k: int = 200,
    use_proto: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Cohort score normalization on cosine similarity (higher is better).

    mode:
      - 'znorm':  (s - mu_g) / sd_g       (gallery-side normalization)
      - 'tnorm':  (s - mu_q) / sd_q       (query-side normalization)
      - 'asnorm': 0.5 * (znorm + tnorm)   (adaptive symmetric normalization)
    """
    unique_cams = sorted({int(c) for c in cams})
    # Precompute query-side cohort stats for every val image once
    q_mu, q_sd = _topk_stats(val_feats, cohort, top_k)

    # Cache (proto_vec, mu_g, sd_g) by sorted tuple of enrolled image indices
    g_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]] = {}
    cohort_T = cohort.T

    part_kd, part_ok, part_sd, part_kgap, part_sgap = [], [], [], [], []
    for enrolled_by_pid, known_q, stranger_q in parts:
        cam_data = {}
        for qc in unique_cams:
            p_vecs, p_ids, p_mus, p_sds = [], [], [], []
            for pid, eidxs in enrolled_by_pid.items():
                ve = eidxs[cams[eidxs] != qc]
                if len(ve) == 0:
                    continue
                if use_proto:
                    key = tuple(sorted(int(x) for x in ve))
                    cached = g_cache.get(key)
                    if cached is None:
                        p = np.mean(val_feats[list(key)], axis=0).astype(np.float32)
                        p = p / max(float(np.linalg.norm(p)), 1e-12)
                        sims_c = p @ cohort_T
                        if top_k < cohort.shape[0]:
                            tv = np.partition(sims_c, -top_k)[-top_k:]
                        else:
                            tv = sims_c
                        cached = (p, float(np.mean(tv)), max(float(np.std(tv)), 1e-4))
                        g_cache[key] = cached
                    p_vecs.append(cached[0])
                    p_ids.append(pid)
                    p_mus.append(cached[1])
                    p_sds.append(cached[2])
                else:
                    # For min-mode, store each gallery image individually
                    for ei in ve:
                        key = (int(ei),)
                        cached = g_cache.get(key)
                        if cached is None:
                            p = val_feats[int(ei)].astype(np.float32)
                            sims_c = p @ cohort_T
                            if top_k < cohort.shape[0]:
                                tv = np.partition(sims_c, -top_k)[-top_k:]
                            else:
                                tv = sims_c
                            cached = (p, float(np.mean(tv)), max(float(np.std(tv)), 1e-4))
                            g_cache[key] = cached
                        p_vecs.append(cached[0])
                        p_ids.append(pid)
                        p_mus.append(cached[1])
                        p_sds.append(cached[2])
            if p_vecs:
                cam_data[qc] = (
                    np.stack(p_vecs, axis=0),
                    np.asarray(p_ids, dtype=np.int64),
                    np.asarray(p_mus, dtype=np.float64),
                    np.asarray(p_sds, dtype=np.float64),
                )

        def score_batch(q_indices: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            n = len(q_indices)
            best_pid = np.full(n, -1, dtype=np.int64)
            best_s = np.full(n, -1e9, dtype=np.float64)
            gap = np.zeros(n, dtype=np.float64)
            q_arr = np.asarray(q_indices, dtype=np.int64)
            q_cams = cams[q_arr]
            for qc in unique_cams:
                if qc not in cam_data:
                    continue
                mask = q_cams == qc
                if not np.any(mask):
                    continue
                mat, p_ids, g_mu, g_sd = cam_data[qc]
                qi = q_arr[mask]
                raw_sim = (val_feats[qi] @ mat.T).astype(np.float64)
                if mode == "znorm":
                    sc = (raw_sim - g_mu[None, :]) / g_sd[None, :]
                elif mode == "tnorm":
                    sc = (raw_sim - q_mu[qi, None]) / q_sd[qi, None]
                elif mode == "asnorm":
                    z = (raw_sim - g_mu[None, :]) / g_sd[None, :]
                    t = (raw_sim - q_mu[qi, None]) / q_sd[qi, None]
                    sc = 0.5 * (z + t)
                else:
                    raise ValueError(mode)

                if use_proto:
                    order = np.argsort(-sc, axis=1)
                    top1 = order[:, 0]
                    top2 = order[:, 1] if sc.shape[1] > 1 else top1
                    s1 = sc[np.arange(sc.shape[0]), top1]
                    s2 = sc[np.arange(sc.shape[0]), top2]
                    best_pid[mask] = p_ids[top1]
                    best_s[mask] = s1
                    gap[mask] = s1 - s2
                else:
                    # Aggregate max score per enrolled PID
                    uniq_p = np.unique(p_ids)
                    pid_scores = np.empty((sc.shape[0], len(uniq_p)), dtype=np.float64)
                    for j, up in enumerate(uniq_p):
                        pid_scores[:, j] = np.max(sc[:, p_ids == up], axis=1)
                    order = np.argsort(-pid_scores, axis=1)
                    top1 = order[:, 0]
                    top2 = order[:, 1] if pid_scores.shape[1] > 1 else top1
                    s1 = pid_scores[np.arange(pid_scores.shape[0]), top1]
                    s2 = pid_scores[np.arange(pid_scores.shape[0]), top2]
                    best_pid[mask] = uniq_p[top1]
                    best_s[mask] = s1
                    gap[mask] = s1 - s2
            return best_pid, best_s, gap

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


def eval_sv_and_iv_from_pack(
    part_kd: List[np.ndarray],
    part_ok: List[np.ndarray],
    part_sd: List[np.ndarray],
    val_feats: np.ndarray,
    score_mode: str,
    val_pids: np.ndarray,
    val_cams: np.ndarray,
    parts,
    fars: Tuple[float, ...] = (0.01, 0.05, 0.10),
    higher_is_better: bool = True,
    cohort: Optional[np.ndarray] = None,
    top_k: int = 200,
    evm_alpha: float = 0.8,
    evm_tau: int = 100,
) -> dict:
    """Compute OpenSet.pdf Eq. 42 Set Verification (SV) and Individual Verification (IV)."""
    # SV directly from partition pack
    pool_sd = np.concatenate(part_sd)
    sv = {}
    for fp in fars:
        thr = float(np.quantile(pool_sd, 1.0 - fp if higher_is_better else fp))
        ttr = float(np.mean([
            np.mean(((kd >= thr) if higher_is_better else (kd <= thr)) & ok)
            for kd, ok in zip(part_kd, part_ok)
        ]))
        sv[f"{int(fp * 100)}%"] = round(ttr, 6)

    # IV: per enrolled target identity, gallery contains ONLY that single target (OpenSet.pdf Sec. IV-A4)
    # Use the first 5 partitions for fast, tight estimate (500 target evaluations!)
    unique_cams = sorted({int(c) for c in val_cams})
    iv_pos_all: List[np.ndarray] = []
    iv_neg_all: List[np.ndarray] = []
    cohort_T = cohort.T if cohort is not None else None
    q_mu, q_sd = (_topk_stats(val_feats, cohort, top_k) if (cohort is not None and score_mode == "asnorm") else (None, None))
    wb_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, float, float]] = {}

    for enrolled_by_pid, known_q, stranger_q in parts[:5]:
        # Build one score array per target pid across all cross-cam queries
        # Pre-group val queries by pid for speed
        e_pids = list(enrolled_by_pid.keys())
        pos_q_by_pid = {p: [] for p in e_pids}
        for qi in known_q:
            pos_q_by_pid[int(val_pids[qi])].append(qi)
        all_eval_q = np.asarray(known_q + stranger_q, dtype=np.int64)
        all_eval_p = val_pids[all_eval_q]
        all_eval_c = val_cams[all_eval_q]

        for pid in e_pids:
            eidxs = enrolled_by_pid[pid]
            if score_mode == "min":
                g_mat = val_feats[eidxs]
                sims = val_feats[all_eval_q] @ g_mat.T
                dists = 1.0 - sims
                # Mask same-cam gallery images
                same_cam = all_eval_c[:, None] == val_cams[eidxs][None, :]
                dists = np.where(same_cam, 999.0, dists)
                valid_q = np.any(~same_cam, axis=1)
                scores = np.min(dists[valid_q], axis=1)
                qp = all_eval_p[valid_q]
            else:
                # Prototype per cross-cam (or single prototype if all enrolled cams differ)
                scores_list, qp_list = [], []
                for qc in unique_cams:
                    ve = eidxs[val_cams[eidxs] != qc]
                    if len(ve) == 0:
                        continue
                    qmask = all_eval_c == qc
                    if not np.any(qmask):
                        continue
                    qi = all_eval_q[qmask]
                    key = tuple(sorted(int(x) for x in ve))
                    if score_mode == "proto":
                        p = np.mean(val_feats[list(key)], axis=0).astype(np.float32)
                        p = p / max(float(np.linalg.norm(p)), 1e-12)
                        sc = (1.0 - (val_feats[qi] @ p)).astype(np.float64)
                    elif score_mode == "asnorm":
                        assert cohort is not None and q_mu is not None and q_sd is not None
                        p = np.mean(val_feats[list(key)], axis=0).astype(np.float32)
                        p = p / max(float(np.linalg.norm(p)), 1e-12)
                        sims_c = p @ cohort_T
                        tv = np.partition(sims_c, -top_k)[-top_k:] if top_k < cohort.shape[0] else sims_c
                        g_mu, g_sd = float(np.mean(tv)), max(float(np.std(tv)), 1e-4)
                        raw = (val_feats[qi] @ p).astype(np.float64)
                        sc = 0.5 * ((raw - g_mu) / g_sd + (raw - q_mu[qi]) / q_sd[qi])
                    elif score_mode == "evm_savg":
                        assert cohort_T is not None
                        cached = wb_cache.get(key)
                        if cached is None:
                            p = np.mean(val_feats[list(key)], axis=0).astype(np.float32)
                            p = p / max(float(np.linalg.norm(p)), 1e-12)
                            dt = evm_alpha * np.clip(1.0 - (p @ cohort_T), 0.0, None)
                            k, lam = fit_weibull_tail(dt, evm_tau)
                            cached = (p, k, lam)
                            wb_cache[key] = cached
                        p, k, lam = cached
                        d = np.clip(1.0 - (val_feats[qi] @ p), 0.0, None).astype(np.float64)
                        sc = np.exp(-np.clip((d / lam) ** k, 0.0, 700.0))
                    else:
                        raise ValueError(score_mode)
                    scores_list.append(sc)
                    qp_list.append(all_eval_p[qmask])
                if not scores_list:
                    continue
                scores = np.concatenate(scores_list)
                qp = np.concatenate(qp_list)
            is_pos = qp == pid
            if np.any(is_pos):
                iv_pos_all.append(scores[is_pos])
            if np.any(~is_pos):
                iv_neg_all.append(scores[~is_pos])

    pos = np.concatenate(iv_pos_all)
    neg = np.concatenate(iv_neg_all)
    iv = {}
    for fp in fars:
        thr = float(np.quantile(neg, 1.0 - fp if higher_is_better else fp))
        ttr = float(np.mean(pos >= thr) if higher_is_better else np.mean(pos <= thr))
        iv[f"{int(fp * 100)}%"] = round(ttr, 6)
    return {"SV_TTR_at_FTR": sv, "IV_TTR_at_FTR": iv}


def split_half_check(
    val_feats: np.ndarray,
    train_feats: np.ndarray,
    val_pids: np.ndarray,
    val_cams: np.ndarray,
    mode: str,
    evm_alpha: float = 0.8,
    evm_tau: int = 100,
    asnorm_k: int = 200,
    margin: float = 0.0,
) -> dict:
    """Calibrate threshold strictly on Half A (75 IDs), test on disjoint Half B (75 IDs) & reverse."""
    uniq = sorted({int(x) for x in val_pids if x > 0})
    rng = np.random.default_rng(12345)
    perm = rng.permutation(uniq)
    half_a = set(int(x) for x in perm[:75])
    half_b = set(int(x) for x in perm[75:])

    results = []
    for name, cal_set, tst_set in (("A->B", half_a, half_b), ("B->A", half_b, half_a)):
        def run_half(pid_set):
            mask = np.array([int(p) in pid_set for p in val_pids], dtype=bool)
            f = val_feats[mask]
            p = val_pids[mask]
            c = val_cams[mask]
            dm = cosine_distance_matrix(f, f)
            pts = build_partitions(p, n_enrolled=50, n_strangers=25, enroll_per_id=3, num_partitions=10, seed=77)
            if mode == "min":
                return eval_proto_or_min(dm, f, p, c, pts, mode="min"), False
            if mode == "prototype":
                return eval_proto_or_min(dm, f, p, c, pts, mode="prototype"), False
            if mode == "asnorm":
                return eval_asnorm(f, train_feats, p, c, pts, mode="asnorm", top_k=asnorm_k, use_proto=True), True
            if mode == "evm_savg":
                return eval_evm_savg(f, train_feats, p, c, pts, alpha=evm_alpha, tau=evm_tau), True
            raise ValueError(mode)

        (ckd, cok, csd, ckg, csg), hib = run_half(cal_set)
        (tkd, tok, tsd, tkg, tsg), _ = run_half(tst_set)
        pool_sd = np.concatenate(csd)
        pool_sg = np.concatenate(csg)
        if margin <= 0.0:
            thr = float(np.quantile(pool_sd, 0.95 if hib else 0.05))
        else:
            elig = pool_sd[pool_sg >= margin]
            frac = 0.05 * len(pool_sd) / max(len(elig), 1)
            thr = float(np.quantile(elig, max(0.0, 1.0 - frac) if hib else min(1.0, frac)))

        sa_l, kr_l, wn_l = [], [], []
        for kd, ok, sd, kg, sg in zip(tkd, tok, tsd, tkg, tsg):
            k_acc = ((kd >= thr) if hib else (kd <= thr)) & (kg >= margin)
            s_acc = ((sd >= thr) if hib else (sd <= thr)) & (sg >= margin)
            sa_l.append(float(np.mean(s_acc)))
            kr_l.append(float(np.mean(~k_acc)))
            wn_l.append(float(np.mean(k_acc & (~ok))))
        results.append({
            "direction": name,
            "thr_cal": round(thr, 5),
            "test_SA": round(float(np.mean(sa_l)), 5),
            "test_KR": round(float(np.mean(kr_l)), 5),
            "test_WN": round(float(np.mean(wn_l)), 5),
        })
    return {
        "mode": mode,
        "margin": margin,
        "mean_oof_SA": round(float(np.mean([r["test_SA"] for r in results])), 5),
        "mean_oof_KR": round(float(np.mean([r["test_KR"] for r in results])), 5),
        "mean_oof_WN": round(float(np.mean([r["test_WN"] for r in results])), 5),
        "folds": results,
    }


def _pack_bits(b: np.ndarray) -> np.ndarray:
    """Pack {-1, +1} or {0, 1} (N, c) array into uint8 (N, c//8)."""
    bits01 = (b > 0).astype(np.uint8)
    return np.packbits(bits01, axis=1)


def _hamming_dist_matrix(q_packed: np.ndarray, g_packed: np.ndarray) -> np.ndarray:
    """Exact pairwise Hamming distance using uint8 XOR + popcount LUT."""
    # (Nq, Ng, nbytes) -> chunked to stay low RAM
    nq = q_packed.shape[0]
    ng = g_packed.shape[0]
    out = np.empty((nq, ng), dtype=np.float32)
    step = 64
    for i in range(0, nq, step):
        xor = np.bitwise_xor(q_packed[i : i + step, None, :], g_packed[None, :, :])
        out[i : i + step] = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.float32)
    return out


def fit_itq(train_x: np.ndarray, n_bits: int, n_iter: int = 30, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative Quantization (Gong & Lazebnik [64] — best unsupervised baseline in OpenSet.pdf)."""
    mu = np.mean(train_x, axis=0, keepdims=True)
    xc = train_x - mu
    # Top n_bits eigenvectors via covariance
    cov = (xc.T @ xc) / max(len(xc) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    w_pca = eigvecs[:, ::-1][:, :n_bits]
    v = xc @ w_pca
    rng = np.random.default_rng(seed)
    r = np.linalg.qr(rng.standard_normal((n_bits, n_bits)))[0]
    for _ in range(n_iter):
        b = np.sign(v @ r)
        b[b == 0] = 1.0
        u, _, vt = np.linalg.svd(b.T @ v, full_matrices=False)
        r = vt.T @ u.T
    return mu, w_pca, r


def fit_xice_reg_simplified(
    train_x: np.ndarray,
    train_pids: np.ndarray,
    train_cams: np.ndarray,
    n_bits: int = 256,
    n_iter: int = 12,
    lam_vcd: float = 0.05,
    lam_ie: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simplified X-ICE(reg) inspired by OpenSet.pdf Sec. III-C/E on camera split {1,2,3} vs {4,5,6}.

    Uses cross-view prototype/sample correlation + VCD ||Wp - Wg||_F^2 + closed-form ridge verification
    loss ||Y - U^T B^T||_F^2 (Eq. 35-36). Clearly labeled 'simplified' (not exact Stiefel/LIBLINEAR Alg. 1).
    """
    p_mask = np.isin(train_cams, [1, 2, 3])
    g_mask = ~p_mask
    # Pair equal counts per shared ID
    xp_list, xg_list, y_list = [], [], []
    uniq_pids = sorted({int(p) for p in train_pids if p > 0})
    pid_to_idx = {p: i for i, p in enumerate(uniq_pids)}
    rng = np.random.default_rng(seed)
    for pid in uniq_pids:
        pi = np.flatnonzero(p_mask & (train_pids == pid))
        gi = np.flatnonzero(g_mask & (train_pids == pid))
        if len(pi) == 0 or len(gi) == 0:
            continue
        k = min(len(pi), len(gi), 8)
        pi = rng.choice(pi, size=k, replace=False)
        gi = rng.choice(gi, size=k, replace=False)
        xp_list.append(train_x[pi])
        xg_list.append(train_x[gi])
        y_list.extend([pid_to_idx[pid]] * k)

    xp = np.concatenate(xp_list, axis=0).astype(np.float64)
    xg = np.concatenate(xg_list, axis=0).astype(np.float64)
    mu_p = np.mean(xp, axis=0, keepdims=True)
    mu_g = np.mean(xg, axis=0, keepdims=True)
    xp = xp - mu_p
    xg = xg - mu_g
    d = xp.shape[1]
    n_pairs = xp.shape[0]
    y_idx = np.asarray(y_list, dtype=np.int64)
    y_mat = np.zeros((len(uniq_pids), n_pairs), dtype=np.float64)
    y_mat[y_idx, np.arange(n_pairs)] = 1.0

    # Initialize Wp, Wg with shared PCA directions
    xc = np.vstack([xp, xg])
    _, eigvecs = np.linalg.eigh((xc.T @ xc) / len(xc))
    w0 = eigvecs[:, ::-1][:, :n_bits].copy()
    wp, wg = w0.copy(), w0.copy()

    # Cross-view covariance matrices (fixed)
    xpt_xp = xp.T @ xp + 1e-2 * np.eye(d)
    xgt_xg = xg.T @ xg + 1e-2 * np.eye(d)
    xpt_xg = xp.T @ xg
    alpha_corr = 0.5  # balances positive correlation vs ridge quantization

    for _ in range(n_iter):
        # Continuous codes & binary codes
        bp = np.sign(xp @ wp)
        bg = np.sign(xg @ wg)
        bp[bp == 0] = 1.0
        bg[bg == 0] = 1.0
        # Ridge update of classifier U (Eq. 36)
        b_avg = 0.5 * (bp + bg)  # (N, c)
        bt_b = b_avg.T @ b_avg + 1.0 * np.eye(n_bits)
        u = np.linalg.solve(bt_b, b_avg.T @ y_mat.T)  # (c, n_ids)
        # Update Wp, Wg jointly with VCD coupling ||Wp - Wg||_F^2
        # (X^T X + lam_vcd I) Wp = X^T Bp + alpha X_p^T X_g Wg + lam_vcd Wg
        rhs_p = xp.T @ bp + alpha_corr * (xpt_xg @ wg) + lam_vcd * wg
        rhs_g = xg.T @ bg + alpha_corr * (xpt_xg.T @ wp) + lam_vcd * wp
        wp_new = np.linalg.solve(xpt_xp + (lam_vcd + alpha_corr * 0.5) * np.eye(d), rhs_p)
        wg_new = np.linalg.solve(xgt_xg + (lam_vcd + alpha_corr * 0.5) * np.eye(d), rhs_g)
        # Orthogonalize columns via QR (keeps balanced uncorrelated bits)
        wp, _ = np.linalg.qr(wp_new)
        wg, _ = np.linalg.qr(wg_new)
        # Discriminative target blend into binary codes (Eq. 34 / 41 spirit)
        # Only used during training; Wp/Wg remain deployed projections.
        disc = (y_mat.T @ u.T)
        bp = np.sign(xp @ wp + lam_ie * disc)
        bg = np.sign(xg @ wg + lam_ie * disc)
        bp[bp == 0] = 1.0
        bg[bg == 0] = 1.0

    return mu_p.astype(np.float32), mu_g.astype(np.float32), wp.astype(np.float32), wg.astype(np.float32)


def run_hashing_benchmark(
    train_feats: np.ndarray,
    train_pids: np.ndarray,
    train_cams: np.ndarray,
    val_feats: np.ndarray,
    val_pids: np.ndarray,
    val_cams: np.ndarray,
    parts,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
) -> dict:
    """Benchmark float32 cosine vs LSH, ITQ, and simplified X-ICE(reg) on val."""
    rows = []

    def eval_dmat(name: str, desc: str, dmat: np.ndarray, bits_per_img: int, bytes_per_img: int, search_ms_100k: float, is_binary: bool) -> dict:
        r1, r5, mAP = closed_set_r1_r5_map(
            dmat[np.ix_(q_idx, g_idx)],
            val_pids[q_idx], val_cams[q_idx], val_pids[g_idx], val_cams[g_idx],
        )
        # Open-set SV on the 20 partitions (min distance across enrolled images)
        part_kd, part_ok, part_sd = [], [], []
        for enrolled_by_pid, known_q, stranger_q in parts:
            kd, ok = [], []
            for qi in known_q:
                qp, qc = int(val_pids[qi]), int(val_cams[qi])
                if not np.any(val_cams[enrolled_by_pid[qp]] != qc):
                    continue
                best_d, best_pid = 1e9, -1
                for pid, eidxs in enrolled_by_pid.items():
                    ve = eidxs[val_cams[eidxs] != qc]
                    if len(ve) == 0:
                        continue
                    d = float(np.min(dmat[qi, ve]))
                    if d < best_d:
                        best_d, best_pid = d, pid
                kd.append(best_d)
                ok.append(best_pid == qp)
            sd = []
            for qi in stranger_q:
                qc = int(val_cams[qi])
                best_d = 1e9
                for pid, eidxs in enrolled_by_pid.items():
                    ve = eidxs[val_cams[eidxs] != qc]
                    if len(ve) == 0:
                        continue
                    d = float(np.min(dmat[qi, ve]))
                    if d < best_d:
                        best_d = d
                if best_d < 1e8:
                    sd.append(best_d)
            part_kd.append(np.asarray(kd))
            part_ok.append(np.asarray(ok, dtype=bool))
            part_sd.append(np.asarray(sd))
        pool_sd = np.concatenate(part_sd)
        sv = {}
        kr5 = 0.0
        for fp in (0.01, 0.05, 0.10):
            thr = float(np.quantile(pool_sd, fp))
            ttr = float(np.mean([np.mean((kd <= thr) & ok) for kd, ok in zip(part_kd, part_ok)]))
            sv[f"{int(fp*100)}%"] = round(ttr, 5)
            if fp == 0.05:
                kr5 = float(np.mean([np.mean(kd > thr) for kd in part_kd]))
        row = {
            "id": name,
            "desc": desc,
            "is_binary": is_binary,
            "bits": bits_per_img,
            "bytes_per_img": bytes_per_img,
            "rank1": round(r1, 5),
            "mAP": round(mAP, 5),
            "KR_at_5pct_FAR": round(kr5, 5),
            "SV_TTR_at_1_5_10": sv,
            "search_ms_100k_1q": round(search_ms_100k, 3),
        }
        print(
            f"[HASH {name:16s}] {bytes_per_img:4d} B/img | R1={r1*100:5.2f}% mAP={mAP*100:5.2f}% | "
            f"KR@5%={kr5*100:5.2f}% | SV@1/5/10={sv['1%']*100:.1f}/{sv['5%']*100:.1f}/{sv['10%']*100:.1f}% | "
            f"100k_search={search_ms_100k:.2f}ms",
            flush=True,
        )
        return row

    # Measure 1-query vs 100,000-gallery CPU search latency (fair single-thread NumPy)
    rng = np.random.default_rng(0)
    g100k_f = l2_normalize(rng.standard_normal((100_000, 512)).astype(np.float32))
    q1_f = l2_normalize(rng.standard_normal((1, 512)).astype(np.float32))
    _ = q1_f @ g100k_f.T  # warmup
    t0 = time.perf_counter()
    for _ in range(20):
        _ = 1.0 - (q1_f @ g100k_f.T)
    f32_ms = (time.perf_counter() - t0) / 20 * 1000.0

    # Baseline float32 cosine
    d_f32 = cosine_distance_matrix(val_feats, val_feats)
    rows.append(eval_dmat("Float32_512d", "Continuous L2-norm cosine", d_f32, 512 * 32, 2048, f32_ms, False))

    for nb in (64, 128, 256):
        # Timing for packed Hamming 1q vs 100k
        nbytes = nb // 8
        g100k_b = rng.integers(0, 256, size=(100_000, nbytes), dtype=np.uint8)
        q1_b = rng.integers(0, 256, size=(1, nbytes), dtype=np.uint8)
        _ = _POPCOUNT_LUT[np.bitwise_xor(q1_b, g100k_b)].sum(axis=1)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = _POPCOUNT_LUT[np.bitwise_xor(q1_b, g100k_b)].sum(axis=1)
        bin_ms = (time.perf_counter() - t0) / 20 * 1000.0

        # 1) LSH (random hyperplane)
        w_lsh = rng.standard_normal((512, nb)).astype(np.float32)
        b_lsh = _pack_bits(val_feats @ w_lsh)
        d_lsh = _hamming_dist_matrix(b_lsh, b_lsh) / nb
        rows.append(eval_dmat(f"LSH_{nb}b", f"Random projection {nb}-bit", d_lsh, nb, nbytes, bin_ms, True))

        # 2) ITQ
        mu, w_pca, r = fit_itq(train_feats, n_bits=nb, n_iter=30, seed=42)
        b_itq = _pack_bits((val_feats - mu) @ w_pca @ r)
        d_itq = _hamming_dist_matrix(b_itq, b_itq) / nb
        rows.append(eval_dmat(f"ITQ_{nb}b", f"Iterative Quantization {nb}-bit", d_itq, nb, nbytes, bin_ms, True))

    # 3) Simplified X-ICE(reg) — 256-bit binary + continuous (isolates binarization loss!)
    mu_p, mu_g, wp, wg = fit_xice_reg_simplified(train_feats, train_pids, train_cams, n_bits=256)
    p_mask = np.isin(val_cams, [1, 2, 3])
    z_cont = np.empty((len(val_feats), 256), dtype=np.float32)
    z_cont[p_mask] = (val_feats[p_mask] - mu_p) @ wp
    z_cont[~p_mask] = (val_feats[~p_mask] - mu_g) @ wg
    z_cont_n = l2_normalize(z_cont)
    d_xice_cont = cosine_distance_matrix(z_cont_n, z_cont_n)

    g100k_256 = l2_normalize(rng.standard_normal((100_000, 256)).astype(np.float32))
    q1_256 = l2_normalize(rng.standard_normal((1, 256)).astype(np.float32))
    t0 = time.perf_counter()
    for _ in range(20):
        _ = 1.0 - (q1_256 @ g100k_256.T)
    f256_ms = (time.perf_counter() - t0) / 20 * 1000.0
    rows.append(eval_dmat("XICE_cont_256d", "Simplified X-ICE(reg) continuous 256-d", d_xice_cont, 256 * 32, 1024, f256_ms, False))

    b_xice = _pack_bits(z_cont)
    d_xice = _hamming_dist_matrix(b_xice, b_xice) / 256.0
    g100k_b256 = rng.integers(0, 256, size=(100_000, 32), dtype=np.uint8)
    q1_b256 = rng.integers(0, 256, size=(1, 32), dtype=np.uint8)
    t0 = time.perf_counter()
    for _ in range(20):
        _ = _POPCOUNT_LUT[np.bitwise_xor(q1_b256, g100k_b256)].sum(axis=1)
    bin256_ms = (time.perf_counter() - t0) / 20 * 1000.0
    rows.append(eval_dmat("XICE_bin_256b", "Simplified X-ICE(reg) 256-bit hash", d_xice, 256, 32, bin256_ms, True))

    return {
        "note": "Hamming timing uses pure Python/NumPy uint8 XOR+LUT (C/SIMD popcount is another ~10-50x faster).",
        "results": rows,
    }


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
    train_paths = [s.path for s in train_s]
    val_paths = [s.path for s in val_s]
    train_pids = np.array([s.pid for s in train_s], dtype=np.int64)
    train_cams = np.array([s.camid for s in train_s], dtype=np.int64)
    val_pids = np.array([s.pid for s in val_s], dtype=np.int64)
    val_cams = np.array([s.camid for s in val_s], dtype=np.int64)

    print(f"Train={len(train_s)} ({len(train_pids_list)} IDs) | Val={len(val_s)} ({len(val_pids_list)} IDs) | device={device}", flush=True)

    # Extract features from all 3 already-trained checkpoints (zero retraining!)
    e0_tr, _ = extract_features_torch(CKPT_E0, train_paths, device)
    e0_va, _ = extract_features_torch(CKPT_E0, val_paths, device)
    e6_tr, _ = extract_features_torch(CKPT_E6, train_paths, device)
    e6_va, _ = extract_features_torch(CKPT_E6, val_paths, device)
    e7_tr, _ = extract_features_torch(CKPT_E7, train_paths, device)
    e7_va, _ = extract_features_torch(CKPT_E7, val_paths, device)

    # Corrupted val features for robustness comparison
    e0_vc, _ = extract_features_torch(CKPT_E0, val_paths, device, corrupt=True)
    e6_vc, _ = extract_features_torch(CKPT_E6, val_paths, device, corrupt=True)
    e7_vc, _ = extract_features_torch(CKPT_E7, val_paths, device, corrupt=True)

    cpu_ms = extract_cpu_ms_per_query(ONNX_E0, val_s[0].path, flip_avg=False)
    q_idx, g_idx = build_val_query_gallery_indices(val_pids.tolist(), val_cams.tolist(), seed=SEED)
    parts = build_partitions(val_pids)

    def get_r1_r5_map(feats: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        dm = cosine_distance_matrix(feats, feats)
        r1, r5, mAP = closed_set_r1_r5_map(
            dm[np.ix_(q_idx, g_idx)],
            val_pids[q_idx], val_cams[q_idx], val_pids[g_idx], val_cams[g_idx],
        )
        return r1, r5, mAP, dm

    r1_e0, r5_e0, map_e0, dm_e0 = get_r1_r5_map(e0_va)
    results_a: List[dict] = []

    # Reference E0 min & prototype
    min_pack_e0 = eval_proto_or_min(dm_e0, e0_va, val_pids, val_cams, parts, mode="min")
    results_a.append(summarize_distance_experiment("E0_min_ref", "Frozen E0 min, k=3", *min_pack_e0, r1_e0, r5_e0, map_e0, cpu_ms))
    proto_pack_e0 = eval_proto_or_min(dm_e0, e0_va, val_pids, val_cams, parts, mode="prototype")
    results_a.append(summarize_distance_experiment("E0_proto_ref", "Frozen E0 prototype", *proto_pack_e0, r1_e0, r5_e0, map_e0, cpu_ms))

    # =========================================================
    # SECTION A1: OpenSet.pdf-inspired Mean Centering (global & per-camera)
    # =========================================================
    print("\n=== A1. Mean Centering (Global & Per-Camera, train means only) ===", flush=True)
    for label, per_cam in (("E0_glob_center_proto", False), ("E0_cam_center_proto", True)):
        tr_c, va_c = camera_center(e0_tr, train_cams, e0_va, val_cams, per_camera=per_cam)
        r1_c, r5_c, map_c, dm_c = get_r1_r5_map(va_c)
        pk = eval_proto_or_min(dm_c, va_c, val_pids, val_cams, parts, mode="prototype")
        results_a.append(summarize_distance_experiment(label, f"{label}", *pk, r1_c, r5_c, map_c, cpu_ms))

    # Also keep per-camera centered features if better
    e0_tr_cc, e0_va_cc = camera_center(e0_tr, train_cams, e0_va, val_cams, per_camera=True)

    # =========================================================
    # SECTION A2: Extended EVM s_avg grid (past prior edge alpha=0.8, tau=100)
    # =========================================================
    print("\n=== A2. Extended EVM s_avg Grid (E0) ===", flush=True)
    best_evm = None
    best_evm_pack = None
    best_evm_cfg = (0.8, 100)
    for alpha in (0.8, 0.9, 1.0, 1.2, 1.5, 2.0):
        for tau in (30, 50, 100):
            pk = eval_evm_savg(e0_va, e0_tr, val_pids, val_cams, parts, alpha=alpha, tau=tau)
            row = summarize_distance_experiment(
                f"E0_EVMavg_a{alpha}_t{tau}",
                f"E0 EVM s_avg alpha={alpha}, tau={tau}",
                *pk, r1_e0, r5_e0, map_e0, cpu_ms, margin=0.0, higher_is_better=True,
            )
            results_a.append(row)
            if best_evm is None or row["known_rejected_mean"] < best_evm["known_rejected_mean"]:
                best_evm = row
                best_evm_pack = pk
                best_evm_cfg = (alpha, tau)
    assert best_evm_pack is not None and best_evm is not None
    # Check margin on best EVM s_avg
    for m in (0.03, 0.05, 0.08):
        results_a.append(summarize_distance_experiment(
            f"E0_BestEVM_m{m:.2f}", f"{best_evm['id']} + margin {m:.2f}",
            *best_evm_pack, r1_e0, r5_e0, map_e0, cpu_ms, margin=m, higher_is_better=True,
        ))

    # =========================================================
    # SECTION A3: Cohort Score Normalization (Z-norm, T-norm, AS-norm)
    # =========================================================
    print("\n=== A3. Cohort Score Normalization (Z-norm / T-norm / AS-norm, E0) ===", flush=True)
    e0_tr_protos = build_id_prototypes(e0_tr, train_pids)  # (601, 512)
    best_asnorm = None
    best_asnorm_pack = None
    best_asnorm_cfg = ("asnorm", "imgs", 200)
    for cname, cohort, k_list in (
        ("imgs", e0_tr, (50, 200, 500)),
        ("idproto", e0_tr_protos, (30, 100, 200)),
    ):
        for k in k_list:
            for mode in ("znorm", "tnorm", "asnorm"):
                pk = eval_asnorm(e0_va, cohort, val_pids, val_cams, parts, mode=mode, top_k=k, use_proto=True)
                row = summarize_distance_experiment(
                    f"E0_{mode}_{cname}_k{k}",
                    f"E0 proto {mode} ({cname} k={k})",
                    *pk, r1_e0, r5_e0, map_e0, cpu_ms, margin=0.0, higher_is_better=True,
                )
                results_a.append(row)
                if best_asnorm is None or row["known_rejected_mean"] < best_asnorm["known_rejected_mean"]:
                    best_asnorm = row
                    best_asnorm_pack = pk
                    best_asnorm_cfg = (mode, cname, k)
    assert best_asnorm_pack is not None and best_asnorm is not None
    for m in (0.3, 0.5, 0.8):
        results_a.append(summarize_distance_experiment(
            f"E0_BestAS_m{m:.1f}", f"{best_asnorm['id']} + margin {m:.1f}",
            *best_asnorm_pack, r1_e0, r5_e0, map_e0, cpu_ms, margin=m, higher_is_better=True,
        ))

    # Also test AS-norm on top of per-camera centered E0!
    print("\n=== A3b. Camera-Centered E0 + AS-norm & EVM ===", flush=True)
    r1_cc, r5_cc, map_cc, _ = get_r1_r5_map(e0_va_cc)
    cc_as_k = best_asnorm_cfg[2]
    cc_cohort = e0_tr_cc if best_asnorm_cfg[1] == "imgs" else build_id_prototypes(e0_tr_cc, train_pids)
    pk_cc_as = eval_asnorm(e0_va_cc, cc_cohort, val_pids, val_cams, parts, mode="asnorm", top_k=cc_as_k, use_proto=True)
    results_a.append(summarize_distance_experiment(
        "E0_camctr_ASnorm", f"Cam-centered E0 + AS-norm ({best_asnorm_cfg[1]} k={cc_as_k})",
        *pk_cc_as, r1_cc, r5_cc, map_cc, cpu_ms, margin=0.0, higher_is_better=True,
    ))
    pk_cc_evm = eval_evm_savg(e0_va_cc, e0_tr_cc, val_pids, val_cams, parts, alpha=best_evm_cfg[0], tau=best_evm_cfg[1])
    results_a.append(summarize_distance_experiment(
        "E0_camctr_EVMavg", f"Cam-centered E0 + EVM s_avg a={best_evm_cfg[0]},t={best_evm_cfg[1]}",
        *pk_cc_evm, r1_cc, r5_cc, map_cc, cpu_ms, margin=0.0, higher_is_better=True,
    ))

    # =========================================================
    # SECTION B: Already-Trained Stage-2 Checkpoints (ZERO retrain)
    # =========================================================
    print("\n=== B. Existing Stage-2 Checkpoints & Feature Fusion (Zero Retrain) ===", flush=True)
    results_b: List[dict] = []
    fusion_specs = [
        ("E6_only", e6_tr, e6_va, e6_vc, cpu_ms),
        ("E7_only", e7_tr, e7_va, e7_vc, cpu_ms),
        ("E0+E6", l2_normalize(np.concatenate([e0_tr, e6_tr], axis=1)),
                  l2_normalize(np.concatenate([e0_va, e6_va], axis=1)),
                  l2_normalize(np.concatenate([e0_vc, e6_vc], axis=1)), cpu_ms * 2.0),
        ("E0+E6+E7", l2_normalize(np.concatenate([e0_tr, e6_tr, e7_tr], axis=1)),
                     l2_normalize(np.concatenate([e0_va, e6_va, e7_va], axis=1)),
                     l2_normalize(np.concatenate([e0_vc, e6_vc, e7_vc], axis=1)), cpu_ms * 3.0),
    ]
    corrupt_summary = []
    # Include E0 corrupted summary for reference
    r1_e0c, _, map_e0c, dm_e0c = get_r1_r5_map(e0_vc)
    pk_e0c_min = eval_proto_or_min(dm_e0c, e0_vc, val_pids, val_cams, parts, mode="min")
    row_e0c = summarize_distance_experiment("E0_corrupt_min", "E0 corrupt min", *pk_e0c_min, r1_e0c, 0.0, map_e0c, cpu_ms)
    pk_e0c_as = eval_asnorm(e0_vc, e0_tr, val_pids, val_cams, parts, mode="asnorm", top_k=200, use_proto=True)
    row_e0c_as = summarize_distance_experiment("E0_corrupt_AS200", "E0 corrupt AS-norm k=200", *pk_e0c_as, r1_e0c, 0.0, map_e0c, cpu_ms, higher_is_better=True)
    corrupt_summary.extend([row_e0c, row_e0c_as])

    best_fusion_pack = {}
    for fname, tr_f, va_f, vc_f, c_ms in fusion_specs:
        r1_f, r5_f, map_f, dm_f = get_r1_r5_map(va_f)
        # min
        pk_min = eval_proto_or_min(dm_f, va_f, val_pids, val_cams, parts, mode="min")
        results_b.append(summarize_distance_experiment(f"{fname}_min", f"{fname} min", *pk_min, r1_f, r5_f, map_f, c_ms))
        # proto & proto+m0.08
        pk_pr = eval_proto_or_min(dm_f, va_f, val_pids, val_cams, parts, mode="prototype")
        results_b.append(summarize_distance_experiment(f"{fname}_proto", f"{fname} prototype", *pk_pr, r1_f, r5_f, map_f, c_ms))
        results_b.append(summarize_distance_experiment(f"{fname}_proto_m0.08", f"{fname} proto + m0.08", *pk_pr, r1_f, r5_f, map_f, c_ms, margin=0.08))
        # AS-norm (using best E0 config type)
        as_cohort = tr_f if best_asnorm_cfg[1] == "imgs" else build_id_prototypes(tr_f, train_pids)
        pk_as = eval_asnorm(va_f, as_cohort, val_pids, val_cams, parts, mode="asnorm", top_k=best_asnorm_cfg[2], use_proto=True)
        results_b.append(summarize_distance_experiment(
            f"{fname}_ASnorm", f"{fname} AS-norm ({best_asnorm_cfg[1]} k={best_asnorm_cfg[2]})",
            *pk_as, r1_f, r5_f, map_f, c_ms, higher_is_better=True,
        ))
        # EVM s_avg (at best E0 alpha/tau — no retuning to avoid overfitting!)
        pk_evm = eval_evm_savg(va_f, tr_f, val_pids, val_cams, parts, alpha=best_evm_cfg[0], tau=best_evm_cfg[1])
        results_b.append(summarize_distance_experiment(
            f"{fname}_EVMavg", f"{fname} EVM s_avg a={best_evm_cfg[0]},t={best_evm_cfg[1]}",
            *pk_evm, r1_f, r5_f, map_f, c_ms, higher_is_better=True,
        ))
        results_b.append(summarize_distance_experiment(
            f"{fname}_EVMavg_m0.05", f"{fname} EVM s_avg + m0.05",
            *pk_evm, r1_f, r5_f, map_f, c_ms, margin=0.05, higher_is_better=True,
        ))
        best_fusion_pack[fname] = (va_f, tr_f, pk_as, pk_evm)

        # Corrupted val check
        r1_fc, _, map_fc, dm_fc = get_r1_r5_map(vc_f)
        pk_fc_as = eval_asnorm(vc_f, tr_f, val_pids, val_cams, parts, mode="asnorm", top_k=200, use_proto=True)
        corrupt_summary.append(summarize_distance_experiment(
            f"{fname}_corrupt_AS200", f"{fname} corrupt AS-norm k=200",
            *pk_fc_as, r1_fc, 0.0, map_fc, c_ms, higher_is_better=True,
        ))

    # =========================================================
    # SECTION C: Disjoint Split-Half Out-of-Fold Generalization Check
    # =========================================================
    print("\n=== C. Disjoint Split-Half Out-of-Fold Check (75 IDs -> 75 IDs) ===", flush=True)
    oof_checks = [
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "min"),
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "prototype"),
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "prototype", margin=0.08),
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "asnorm", asnorm_k=200),
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "evm_savg", evm_alpha=best_evm_cfg[0], evm_tau=best_evm_cfg[1]),
        split_half_check(e0_va, e0_tr, val_pids, val_cams, "evm_savg", evm_alpha=best_evm_cfg[0], evm_tau=best_evm_cfg[1], margin=0.05),
    ]
    for r in oof_checks:
        print(
            f"[OOF {r['mode']:10s} m={r['margin']:.2f}] "
            f"SA={r['mean_oof_SA']*100:4.2f}% KR={r['mean_oof_KR']*100:5.2f}% WN={r['mean_oof_WN']*100:4.2f}%",
            flush=True,
        )

    # =========================================================
    # SECTION D: OpenSet.pdf SV vs IV + X-ICE / Hashing Benchmark
    # =========================================================
    print("\n=== D1. OpenSet.pdf Eq. 42: SV vs IV (Continuous Models on E0) ===", flush=True)
    sv_iv = {
        "E0_min": eval_sv_and_iv_from_pack(min_pack_e0[0], min_pack_e0[1], min_pack_e0[2], e0_va, "min", val_pids, val_cams, parts, higher_is_better=False),
        "E0_proto": eval_sv_and_iv_from_pack(proto_pack_e0[0], proto_pack_e0[1], proto_pack_e0[2], e0_va, "proto", val_pids, val_cams, parts, higher_is_better=False),
        "E0_ASnorm_200": eval_sv_and_iv_from_pack(
            best_asnorm_pack[0], best_asnorm_pack[1], best_asnorm_pack[2],
            e0_va, "asnorm", val_pids, val_cams, parts, higher_is_better=True,
            cohort=e0_tr if best_asnorm_cfg[1] == "imgs" else e0_tr_protos, top_k=best_asnorm_cfg[2],
        ),
        "E0_EVMavg_best": eval_sv_and_iv_from_pack(
            best_evm_pack[0], best_evm_pack[1], best_evm_pack[2],
            e0_va, "evm_savg", val_pids, val_cams, parts, higher_is_better=True,
            cohort=e0_tr, evm_alpha=best_evm_cfg[0], evm_tau=best_evm_cfg[1],
        ),
    }
    for k, v in sv_iv.items():
        print(f"[SV/IV {k:16s}] SV@1/5/10={v['SV_TTR_at_FTR']['1%']*100:.1f}/{v['SV_TTR_at_FTR']['5%']*100:.1f}/{v['SV_TTR_at_FTR']['10%']*100:.1f}% | "
              f"IV@1/5/10={v['IV_TTR_at_FTR']['1%']*100:.1f}/{v['IV_TTR_at_FTR']['5%']*100:.1f}/{v['IV_TTR_at_FTR']['10%']*100:.1f}%", flush=True)

    print("\n=== D2. OpenSet.pdf Hashing Benchmark (LSH, ITQ, Simplified X-ICE(reg)) ===", flush=True)
    hashing = run_hashing_benchmark(e0_tr, train_pids, train_cams, e0_va, val_pids, val_cams, parts, q_idx, g_idx)

    elapsed = time.perf_counter() - t_start
    payload = {
        "split": "validation_only (150 val IDs; 601 train IDs used strictly as cohort/impostor/projection fit)",
        "elapsed_sec": round(elapsed, 2),
        "best_e0_evm_cfg": {"alpha": best_evm_cfg[0], "tau": best_evm_cfg[1]},
        "best_e0_asnorm_cfg": {"mode": best_asnorm_cfg[0], "cohort": best_asnorm_cfg[1], "top_k": best_asnorm_cfg[2]},
        "section_A_e0_methods": results_a,
        "section_B_stage2_and_fusion": results_b,
        "section_B_corrupted_val": corrupt_summary,
        "section_C_split_half_oof": oof_checks,
        "section_D1_sv_vs_iv": sv_iv,
        "section_D2_hashing_benchmark": hashing,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s -> Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
