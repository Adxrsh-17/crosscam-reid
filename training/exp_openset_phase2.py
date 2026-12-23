"""Phase 2 open-set recognition & gallery-size stability benchmark.

Grounded in three papers:
  - Hermans, Beyer & Leibe (2017): convex mean embedding for multi-shot targets.
  - Luo et al. (CVPRW 2019): BNNeck + cosine metric framing.
  - Geng, Huang & Chen (2020): openness/N-aware thresholds, OSNN/NNDR ratio,
    EVT/EVM tail-size sensitivity, KUC cohorts (601 train IDs), Youden's J, AUROC.

Strict data hygiene:
  - `--mode val`: uses ONLY splits/train_ids.txt (601 IDs, AS-norm/EVM cohort) and
    splits/val_ids.txt (150 IDs, 20 seeded partitions). Zero test files are read.
  - `--mode posthoc`: runs ONE frozen pass on official query/ and bounding_box_test/
    across Phase 5 seeds [101..105] for N in [25, 100, 600], using ONLY the settings
    and t(N) calibration saved in training/logs/exp_openset_phase2_val.json.
    All test numbers are explicitly labeled POST-HOC.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import cosine_distance_matrix, l2_normalize
from training.final_test import preprocess_pil
from training.train import OSNetReID

CKPT_E0 = Path("checkpoints/osnet_x1_0_s42_best.pt")
VAL_OUT = Path("training/logs/exp_openset_phase2_val.json")
TEST_OUT = Path("training/logs/exp_openset_phase2_posthoc.json")

TARGET_SA = 0.05
ENROLL_PER_ID = 3
VAL_PARTITIONS = 20
VAL_STRANGERS = 50
VAL_N_GRID = [10, 25, 40, 60, 80, 100]
TEST_SEEDS = [101, 102, 103, 104, 105]
TEST_STRANGERS = 150
TEST_N_GRID = [25, 100, 600]

ASNORM_K = 50
EVM_TAU_GRID = [50, 100, 200]
EVM_ALPHA_GRID = [0.6, 0.8]


@torch.no_grad()
def extract_features(ckpt_path: Path, paths: List[Path], device: torch.device, batch_size: int = 128) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    model = OSNetReID(num_classes=state["classifier.weight"].shape[0]).to(device)
    model.load_state_dict(state)
    model.eval()
    feats: List[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch = np.stack([preprocess_pil(p) for p in paths[start : start + batch_size]], axis=0)
        out = model(torch.from_numpy(batch).to(device))
        feats.append(out.float().cpu().numpy())
    return l2_normalize(np.concatenate(feats, axis=0))


def fit_weibull_tail(dists: np.ndarray, tail_size: int) -> Tuple[float, float]:
    """Fit a 2-parameter Weibull distribution to the smallest `tail_size` distances (MLE)."""
    d = np.sort(np.asarray(dists, dtype=np.float64))
    d = d[d > 1e-6][: max(10, tail_size)]
    n = len(d)
    log_d = np.log(d)

    def nll(params: np.ndarray) -> float:
        k = float(np.exp(params[0]))
        lam = float(np.exp(params[1]))
        if k < 0.2 or k > 25.0 or lam < 1e-4 or lam > 10.0:
            return 1e12
        z = np.clip(d / lam, 1e-12, 1e6)
        return float(-(n * np.log(k) - n * k * np.log(lam) + (k - 1.0) * log_d.sum() - (z ** k).sum()))

    res = minimize(nll, x0=np.array([np.log(3.0), np.log(np.median(d) + 1e-4)]), method="Nelder-Mead")
    k = float(np.clip(np.exp(res.x[0]), 0.2, 25.0))
    lam = float(np.clip(np.exp(res.x[1]), 1e-4, 10.0))
    return k, lam


def compute_evm_params(
    enroll_vecs: np.ndarray,
    cohort_vecs: np.ndarray,
    alpha: float,
    tail_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-enrolled-vector Weibull (kappa, lambda) using ONLY training cohort impostors."""
    d_mat = np.clip(1.0 - (enroll_vecs @ cohort_vecs.T), 1e-6, 2.0) * alpha
    ks = np.empty(len(enroll_vecs), dtype=np.float32)
    lams = np.empty(len(enroll_vecs), dtype=np.float32)
    for i in range(len(enroll_vecs)):
        k, lam = fit_weibull_tail(d_mat[i], tail_size=tail_size)
        ks[i] = k
        lams[i] = lam
    return ks, lams


def compute_asnorm_stats(vecs: np.ndarray, cohort_vecs: np.ndarray, k: int = ASNORM_K) -> Tuple[np.ndarray, np.ndarray]:
    sim = vecs @ cohort_vecs.T
    idx = np.argpartition(sim, -k, axis=1)[:, -k:]
    topk = np.take_along_axis(sim, idx, axis=1)
    return topk.mean(axis=1).astype(np.float32), (topk.std(axis=1) + 1e-6).astype(np.float32)


def compute_auroc(known_scores: np.ndarray, stranger_scores: np.ndarray, higher_is_better: bool) -> float:
    """Exact rank-sum AUROC (Mann-Whitney U) without external dependencies."""
    k = np.asarray(known_scores, dtype=np.float64)
    s = np.asarray(stranger_scores, dtype=np.float64)
    if not higher_is_better:
        k, s = -k, -s
    # Subsample deterministically only if huge (>200k total) to keep runtime crisp
    rng = np.random.default_rng(0)
    if len(k) > 100000:
        k = rng.choice(k, 100000, replace=False)
    if len(s) > 100000:
        s = rng.choice(s, 100000, replace=False)
    all_s = np.concatenate([k, s])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    rk = ranks[: len(k)].sum()
    n1, n0 = float(len(k)), float(len(s))
    return float((rk - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))


def score_partition_targets(
    method: str,
    q_feats: np.ndarray,
    e_feats: np.ndarray,
    e_pids: np.ndarray,
    unique_pids: np.ndarray,
    q_cohort_mu: Optional[np.ndarray] = None,
    q_cohort_sd: Optional[np.ndarray] = None,
    cohort_vecs: Optional[np.ndarray] = None,
    evm_k: Optional[np.ndarray] = None,
    evm_lam: Optional[np.ndarray] = None,
    evm_alpha: float = 0.8,
    evm_tau: int = 100,
    q_pids: Optional[np.ndarray] = None,
    q_cams: Optional[np.ndarray] = None,
    e_cams: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, np.ndarray]:
    """Return (top1_score, top2_score, top1_pid, higher_is_better, cpu_ms_per_query, valid_mask).

    When q_pids, q_cams, and e_cams are provided, enrolled images sharing BOTH
    identity and camera with a known query are excluded (matching final_test.py).
    Known queries with zero cross-camera enrolled images are marked invalid.
    """
    t0 = time.perf_counter()
    valid_mask = np.ones(len(q_feats), dtype=bool)
    pid_to_col = {int(pid): j for j, pid in enumerate(unique_pids)}
    pid_to_eidxs = {int(pid): np.where(e_pids == pid)[0] for pid in unique_pids}

    if method == "min":
        d_img = cosine_distance_matrix(q_feats, e_feats)
        scores = np.empty((len(q_feats), len(unique_pids)), dtype=np.float32)
        for j, pid in enumerate(unique_pids):
            scores[:, j] = d_img[:, pid_to_eidxs[int(pid)]].min(axis=1)
        if q_pids is not None and q_cams is not None and e_cams is not None:
            for i in range(len(q_feats)):
                qp = int(q_pids[i])
                if qp not in pid_to_col:
                    continue
                eidxs = pid_to_eidxs[qp]
                keep = eidxs[e_cams[eidxs] != q_cams[i]]
                if len(keep) == 0:
                    valid_mask[i] = False
                elif len(keep) < len(eidxs):
                    scores[i, pid_to_col[qp]] = d_img[i, keep].min()
        hib = False
    elif method in ("proto", "asnorm"):
        protos = np.empty((len(unique_pids), e_feats.shape[1]), dtype=np.float32)
        for j, pid in enumerate(unique_pids):
            protos[j] = e_feats[pid_to_eidxs[int(pid)]].mean(axis=0)
        protos = l2_normalize(protos)
        if method == "proto":
            scores = cosine_distance_matrix(q_feats, protos)
            hib = False
        else:
            assert cohort_vecs is not None and q_cohort_mu is not None and q_cohort_sd is not None
            p_mu, p_sd = compute_asnorm_stats(protos, cohort_vecs, k=ASNORM_K)
            sim = q_feats @ protos.T
            z_q = (sim - q_cohort_mu[:, None]) / q_cohort_sd[:, None]
            z_p = (sim - p_mu[None, :]) / p_sd[None, :]
            scores = 0.5 * (z_q + z_p)
            hib = True
        if q_pids is not None and q_cams is not None and e_cams is not None:
            for i in range(len(q_feats)):
                qp = int(q_pids[i])
                if qp not in pid_to_col:
                    continue
                eidxs = pid_to_eidxs[qp]
                keep = eidxs[e_cams[eidxs] != q_cams[i]]
                if len(keep) == 0:
                    valid_mask[i] = False
                elif len(keep) < len(eidxs):
                    sub_proto = l2_normalize(e_feats[keep].mean(axis=0, keepdims=True))
                    col = pid_to_col[qp]
                    if method == "proto":
                        scores[i, col] = float(1.0 - (q_feats[i] @ sub_proto[0]))
                    else:
                        sub_mu, sub_sd = compute_asnorm_stats(sub_proto, cohort_vecs, k=ASNORM_K)
                        s_val = float(q_feats[i] @ sub_proto[0])
                        z_q = (s_val - float(q_cohort_mu[i])) / float(q_cohort_sd[i])
                        z_p = (s_val - float(sub_mu[0])) / float(sub_sd[0])
                        scores[i, col] = 0.5 * (z_q + z_p)
    elif method == "evm_savg":
        if evm_k is None or evm_lam is None:
            assert cohort_vecs is not None
            ks, lams = compute_evm_params(e_feats, cohort_vecs, alpha=evm_alpha, tail_size=evm_tau)
        else:
            ks, lams = evm_k, evm_lam
        d_img = np.clip(1.0 - (q_feats @ e_feats.T), 1e-6, 2.0)
        psi = np.exp(-((d_img / lams[None, :]) ** ks[None, :]))
        scores = np.empty((len(q_feats), len(unique_pids)), dtype=np.float32)
        for j, pid in enumerate(unique_pids):
            scores[:, j] = psi[:, pid_to_eidxs[int(pid)]].mean(axis=1)
        if q_pids is not None and q_cams is not None and e_cams is not None:
            for i in range(len(q_feats)):
                qp = int(q_pids[i])
                if qp not in pid_to_col:
                    continue
                eidxs = pid_to_eidxs[qp]
                keep = eidxs[e_cams[eidxs] != q_cams[i]]
                if len(keep) == 0:
                    valid_mask[i] = False
                elif len(keep) < len(eidxs):
                    scores[i, pid_to_col[qp]] = psi[i, keep].mean()
        hib = True
    else:
        raise ValueError(method)

    order = np.argsort(-scores if hib else scores, axis=1)
    top1_idx = order[:, 0]
    top2_idx = order[:, 1]
    rows = np.arange(len(q_feats))
    top1 = scores[rows, top1_idx]
    top2 = scores[rows, top2_idx]
    pred_pid = unique_pids[top1_idx]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(q_feats))
    return top1, top2, pred_pid, hib, elapsed_ms, valid_mask


def eval_with_rule(
    k_t1: np.ndarray,
    k_t2: np.ndarray,
    k_correct: np.ndarray,
    s_t1: np.ndarray,
    s_t2: np.ndarray,
    thr: float,
    hib: bool,
    margin: float = 0.0,
    nndr_max: Optional[float] = None,
) -> Dict[str, float]:
    if hib:
        k_acc = k_t1 >= thr
        s_acc = s_t1 >= thr
        if margin > 0.0:
            k_acc &= (k_t1 - k_t2) >= margin
            s_acc &= (s_t1 - s_t2) >= margin
    else:
        k_acc = k_t1 <= thr
        s_acc = s_t1 <= thr
        if margin > 0.0:
            k_acc &= (k_t2 - k_t1) >= margin
            s_acc &= (s_t2 - s_t1) >= margin
        if nndr_max is not None:
            k_ratio = k_t1 / np.maximum(k_t2, 1e-6)
            s_ratio = s_t1 / np.maximum(s_t2, 1e-6)
            k_acc &= k_ratio <= nndr_max
            s_acc &= s_ratio <= nndr_max

    sa = float(s_acc.mean())
    kr = float((~k_acc).mean())
    wn = float((k_acc & (~k_correct)).mean())
    tpir = float((k_acc & k_correct).mean())
    youden = tpir + (1.0 - sa) - 1.0
    return {"sa": sa, "kr": kr, "wn": wn, "tpir": tpir, "youden_j": youden}


def calibrate_thr(
    s_t1: np.ndarray,
    s_t2: np.ndarray,
    target_sa: float,
    hib: bool,
    margin: float = 0.0,
    nndr_max: Optional[float] = None,
) -> float:
    if hib:
        pass_mask = (s_t1 - s_t2) >= margin if margin > 0.0 else np.ones(len(s_t1), dtype=bool)
        passed = s_t1[pass_mask]
        if len(passed) == 0:
            return float("inf")
        frac = target_sa * len(s_t1) / len(passed)
        if frac >= 1.0:
            return float(passed.min() - 1e-6)
        return float(np.quantile(passed, 1.0 - frac))
    else:
        pass_mask = np.ones(len(s_t1), dtype=bool)
        if margin > 0.0:
            pass_mask &= (s_t2 - s_t1) >= margin
        if nndr_max is not None:
            pass_mask &= (s_t1 / np.maximum(s_t2, 1e-6)) <= nndr_max
        passed = s_t1[pass_mask]
        if len(passed) == 0:
            return float("-inf")
        frac = target_sa * len(s_t1) / len(passed)
        if frac >= 1.0:
            return float(passed.max() + 1e-6)
        return float(np.quantile(passed, frac))


def fit_gumbel_log_n(ns: List[int], thrs: List[float]) -> Tuple[float, float]:
    """Fit t(N) = a + b * ln(N) by ordinary least squares."""
    x = np.log(np.asarray(ns, dtype=np.float64))
    y = np.asarray(thrs, dtype=np.float64)
    A = np.column_stack([np.ones_like(x), x])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)


def summarize(rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for k in rows[0].keys():
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        out[k] = {"mean": round(float(vals.mean()), 6), "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)}
    return out


def build_val_pools(
    val_feats: np.ndarray,
    val_pids: np.ndarray,
    val_cams: np.ndarray,
    cohort_vecs: np.ndarray,
    val_q_mu: np.ndarray,
    val_q_sd: np.ndarray,
    method: str,
    n_targets: int,
    n_parts: int = VAL_PARTITIONS,
    evm_k_all: Optional[np.ndarray] = None,
    evm_lam_all: Optional[np.ndarray] = None,
    evm_alpha: float = 0.8,
    evm_tau: int = 100,
) -> Tuple[List[Dict], bool, float]:
    unique_all = np.unique(val_pids)
    by_pid = {int(pid): np.where(val_pids == pid)[0] for pid in unique_all}
    eligible = np.array([pid for pid in unique_all if len(by_pid[int(pid)]) > ENROLL_PER_ID])
    pools = []
    hib = False
    ms_list = []

    for p_idx in range(n_parts):
        rng = np.random.default_rng(1000 + p_idx)
        perm = rng.permutation(eligible)
        stranger_pids = perm[:VAL_STRANGERS]
        known_pids = np.sort(perm[VAL_STRANGERS : VAL_STRANGERS + n_targets])

        e_idxs = []
        kq_idxs = []
        for pid in known_pids:
            idxs = by_pid[int(pid)].copy()
            rng.shuffle(idxs)
            e_idxs.extend(idxs[:ENROLL_PER_ID])
            kq_idxs.extend(idxs[ENROLL_PER_ID:])
        sq_idxs = []
        for pid in stranger_pids:
            sq_idxs.extend(by_pid[int(pid)])

        e_arr = np.asarray(e_idxs)
        kq_arr = np.asarray(kq_idxs)
        sq_arr = np.asarray(sq_idxs)

        # Single combined call for known + stranger queries against enrolled set
        all_q = np.concatenate([kq_arr, sq_arr])
        t1, t2, pred, hib, ms, _ = score_partition_targets(
            method=method,
            q_feats=val_feats[all_q],
            e_feats=val_feats[e_arr],
            e_pids=val_pids[e_arr],
            unique_pids=known_pids,
            q_cohort_mu=val_q_mu[all_q],
            q_cohort_sd=val_q_sd[all_q],
            cohort_vecs=cohort_vecs,
            evm_k=evm_k_all[e_arr] if evm_k_all is not None else None,
            evm_lam=evm_lam_all[e_arr] if evm_lam_all is not None else None,
            evm_alpha=evm_alpha,
            evm_tau=evm_tau,
        )
        nk = len(kq_arr)
        pools.append({
            "k_t1": t1[:nk], "k_t2": t2[:nk], "k_correct": pred[:nk] == val_pids[kq_arr],
            "s_t1": t1[nk:], "s_t2": t2[nk:],
        })
        ms_list.append(ms)

    return pools, hib, float(np.mean(ms_list))


def run_val_mode() -> None:
    ds_dir = get_dataset_dir()
    train_ids = load_id_list(Path("splits/train_ids.txt"))
    val_ids = load_id_list(Path("splits/val_ids.txt"))
    assert len(set(train_ids) & set(val_ids)) == 0

    all_train, _, _ = load_folder(ds_dir / "bounding_box_train", keep_distractors=False)
    train_items = filter_by_pids(all_train, set(train_ids))
    val_items = filter_by_pids(all_train, set(val_ids))
    print(f"[VAL] Extracting E0 features: train_cohort={len(train_items)}, val={len(val_items)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort_vecs = extract_features(CKPT_E0, [s.path for s in train_items], device)
    val_feats = extract_features(CKPT_E0, [s.path for s in val_items], device)
    val_pids = np.asarray([s.pid for s in val_items], dtype=np.int32)
    val_cams = np.asarray([s.camid for s in val_items], dtype=np.int32)

    val_q_mu, val_q_sd = compute_asnorm_stats(val_feats, cohort_vecs, k=ASNORM_K)

    # Precompute N=100 pools for each base scorer to pick clean settings on val only
    print("[VAL] Comparing scorers & ambiguity rules at N=100 (20 partitions)...")
    p_min_100, hib_min, ms_min = build_val_pools(val_feats, val_pids, val_cams, cohort_vecs, val_q_mu, val_q_sd, "min", 100)
    p_pro_100, hib_pro, ms_pro = build_val_pools(val_feats, val_pids, val_cams, cohort_vecs, val_q_mu, val_q_sd, "proto", 100)
    p_asn_100, hib_asn, ms_asn = build_val_pools(val_feats, val_pids, val_cams, cohort_vecs, val_q_mu, val_q_sd, "asnorm", 100)

    def eval_config(pools, hib, margin=0.0, nndr_max=None):
        s_all_1 = np.concatenate([p["s_t1"] for p in pools])
        s_all_2 = np.concatenate([p["s_t2"] for p in pools])
        k_all_1 = np.concatenate([p["k_t1"] for p in pools])
        thr = calibrate_thr(s_all_1, s_all_2, TARGET_SA, hib, margin=margin, nndr_max=nndr_max)
        per_part = [eval_with_rule(p["k_t1"], p["k_t2"], p["k_correct"], p["s_t1"], p["s_t2"], thr, hib, margin=margin, nndr_max=nndr_max) for p in pools]
        thr_1pct = calibrate_thr(s_all_1, s_all_2, 0.01, hib, margin=margin, nndr_max=nndr_max)
        tpir_1pct = float(np.mean([eval_with_rule(p["k_t1"], p["k_t2"], p["k_correct"], p["s_t1"], p["s_t2"], thr_1pct, hib, margin=margin, nndr_max=nndr_max)["tpir"] for p in pools]))
        auroc = compute_auroc(k_all_1, s_all_1, hib)
        return {"thr_5pct": round(thr, 6), "auroc": round(auroc, 6), "tpir_1pct": round(tpir_1pct, 6), "summary": summarize(per_part)}

    # Proto: additive margin vs OSNN/NNDR ratio (Open Set 3.pdf)
    proto_add_sweep = {}
    for m in (0.0, 0.04, 0.06, 0.08, 0.10):
        proto_add_sweep[str(m)] = eval_config(p_pro_100, hib_pro, margin=m)
    proto_nndr_sweep = {}
    for r in (0.70, 0.75, 0.80, 0.85, 0.90, 1.00):
        proto_nndr_sweep[str(r)] = eval_config(p_pro_100, hib_pro, nndr_max=r)

    # AS-norm margin sweep
    asnorm_sweep = {}
    for m in (0.0, 0.4, 0.8):
        asnorm_sweep[str(m)] = eval_config(p_asn_100, hib_asn, margin=m)

    # EVM tail-size tau sensitivity (Open Set 3.pdf caveat)
    print("[VAL] Running EVM tail-size sensitivity check (train cohort only)...", flush=True)
    evm_sweep = {}
    evm_params_cache: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray]] = {}
    best_evm_key = None
    best_evm_kr = 1.0
    best_evm_ms = 0.0
    for alpha in EVM_ALPHA_GRID:
        for tau in EVM_TAU_GRID:
            print(f"  fitting Weibull once for val (alpha={alpha}, tau={tau})...", flush=True)
            ek, el = compute_evm_params(val_feats, cohort_vecs, alpha=alpha, tail_size=tau)
            evm_params_cache[(alpha, tau)] = (ek, el)
            p_e, hib_e, ms_e = build_val_pools(val_feats, val_pids, val_cams, cohort_vecs, val_q_mu, val_q_sd, "evm_savg", 100, evm_k_all=ek, evm_lam_all=el, evm_alpha=alpha, evm_tau=tau)
            for m in (0.0, 0.05):
                key = f"a{alpha}_tau{tau}_m{m}"
                res = eval_config(p_e, hib_e, margin=m)
                res["cpu_ms_per_query"] = round(ms_e, 4)
                evm_sweep[key] = res
                kr = res["summary"]["kr"]["mean"]
                if kr < best_evm_kr:
                    best_evm_kr = kr
                    best_evm_key = (alpha, tau, m)
                    best_evm_ms = ms_e

    best_proto_m = min(proto_add_sweep, key=lambda k: proto_add_sweep[k]["summary"]["kr"]["mean"])
    best_proto_nndr = min(proto_nndr_sweep, key=lambda k: proto_nndr_sweep[k]["summary"]["kr"]["mean"])
    best_asn_m = min(asnorm_sweep, key=lambda k: asnorm_sweep[k]["summary"]["kr"]["mean"])

    print(f"[VAL] Selected strictly on val:")
    print(f"  proto_add:  m={best_proto_m}, KR={proto_add_sweep[best_proto_m]['summary']['kr']['mean']*100:.2f}%")
    print(f"  proto_nndr: r={best_proto_nndr}, KR={proto_nndr_sweep[best_proto_nndr]['summary']['kr']['mean']*100:.2f}%")
    print(f"  asnorm_k50: m={best_asn_m}, KR={asnorm_sweep[best_asn_m]['summary']['kr']['mean']*100:.2f}%")
    print(f"  evm_savg:   a={best_evm_key[0]}, tau={best_evm_key[1]}, m={best_evm_key[2]}, KR={best_evm_kr*100:.2f}%")

    # Now calibrate N-aware threshold curves t(N) = a + b * ln(N) strictly on VAL N in [10,25,40,60,80,100]
    print("[VAL] Fitting N-aware threshold curves t(N) = a + b * ln(N) on val N in", VAL_N_GRID)
    candidates = [
        {"id": "min_dist", "method": "min", "margin": 0.0, "nndr_max": None, "alpha": 0.8, "tau": 100, "ms": ms_min},
        {"id": "proto_add", "method": "proto", "margin": float(best_proto_m), "nndr_max": None, "alpha": 0.8, "tau": 100, "ms": ms_pro},
        {"id": "proto_nndr", "method": "proto", "margin": 0.0, "nndr_max": float(best_proto_nndr), "alpha": 0.8, "tau": 100, "ms": ms_pro},
        {"id": "asnorm_k50", "method": "asnorm", "margin": float(best_asn_m), "nndr_max": None, "alpha": 0.8, "tau": 100, "ms": ms_asn},
        {"id": "evm_savg", "method": "evm_savg", "margin": float(best_evm_key[2]), "nndr_max": None, "alpha": float(best_evm_key[0]), "tau": int(best_evm_key[1]), "ms": best_evm_ms},
    ]

    val_curves = {}
    for c in candidates:
        obs = {}
        ns_fit, thrs_fit = [], []
        for n_t in VAL_N_GRID:
            ek, el = evm_params_cache[(c["alpha"], c["tau"])] if c["method"] == "evm_savg" else (None, None)
            pools, hib, ms_n = build_val_pools(
                val_feats, val_pids, val_cams, cohort_vecs, val_q_mu, val_q_sd,
                c["method"], n_t, evm_k_all=ek, evm_lam_all=el, evm_alpha=c["alpha"], evm_tau=c["tau"],
            )
            res = eval_config(pools, hib, margin=c["margin"], nndr_max=c["nndr_max"])
            obs[str(n_t)] = res
            ns_fit.append(n_t)
            thrs_fit.append(res["thr_5pct"])

        # Validate extrapolation inside val: fit on N<=60, predict N=100
        a_check, b_check = fit_gumbel_log_n(ns_fit[:4], thrs_fit[:4])
        pred_100 = a_check + b_check * math.log(100.0)
        err_100 = pred_100 - obs["100"]["thr_5pct"]

        # Fit final curve on all val N in [10..100], predict N=600 (ZERO test data!)
        a_full, b_full = fit_gumbel_log_n(ns_fit, thrs_fit)
        t25 = obs["25"]["thr_5pct"]
        t100 = obs["100"]["thr_5pct"]
        t600_pred = a_full + b_full * math.log(600.0)
        val_curves[c["id"]] = {
            **c,
            "hib": bool(c["method"] in ("asnorm", "evm_savg")),
            "obs_by_n": obs,
            "log_n_fit": {"a": round(a_full, 6), "b": round(b_full, 6), "holdout_100_pred_err": round(float(err_100), 6)},
            "locked_thresholds": {"25": round(float(t25), 6), "100": round(float(t100), 6), "600": round(float(t600_pred), 6)},
            "fixed_100_threshold": round(float(t100), 6),
        }
        print(f"  {c['id']:12s}: t(25)={t25:.4f}, t(100)={t100:.4f}, t(600)_pred={t600_pred:.4f} (val N<=60->100 err={err_100:+.4f})")

    out = {
        "computer": platform.node(),
        "split": "splits/train_ids.txt (601 cohort) + splits/val_ids.txt (150 val, 20 partitions)",
        "target_sa": TARGET_SA,
        "proto_add_sweep": proto_add_sweep,
        "proto_nndr_sweep": proto_nndr_sweep,
        "asnorm_sweep": asnorm_sweep,
        "evm_sweep": evm_sweep,
        "locked_methods": val_curves,
    }
    VAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    VAL_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[VAL] Saved {VAL_OUT}")


def run_posthoc_mode() -> None:
    if not VAL_OUT.is_file():
        raise FileNotFoundError(f"Run --mode val first to produce {VAL_OUT}.")
    val_cfg = json.loads(VAL_OUT.read_text(encoding="utf-8"))
    locked = val_cfg["locked_methods"]

    ds_dir = get_dataset_dir()
    train_ids = load_id_list(Path("splits/train_ids.txt"))
    all_train, _, _ = load_folder(ds_dir / "bounding_box_train", keep_distractors=False)
    train_items = filter_by_pids(all_train, set(train_ids))
    q_items, _, _ = load_folder(ds_dir / "query", keep_distractors=False)
    g_items, _, _ = load_folder(ds_dir / "bounding_box_test", keep_distractors=True)
    eligible = sorted({s.pid for s in g_items if s.pid > 0})
    assert len(eligible) == 750, f"Expected 750 eligible test IDs, got {len(eligible)}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[POST-HOC] Extracting E0 features: cohort={len(train_items)}, query={len(q_items)}, gallery={len(g_items)}")
    cohort_vecs = extract_features(CKPT_E0, [s.path for s in train_items], device)
    q_feats = extract_features(CKPT_E0, [s.path for s in q_items], device)
    g_feats = extract_features(CKPT_E0, [s.path for s in g_items], device)
    q_pids = np.asarray([s.pid for s in q_items], dtype=np.int32)
    q_cams = np.asarray([s.camid for s in q_items], dtype=np.int32)
    g_pids = np.asarray([s.pid for s in g_items], dtype=np.int32)
    g_cams = np.asarray([s.camid for s in g_items], dtype=np.int32)
    q_mu, q_sd = compute_asnorm_stats(q_feats, cohort_vecs, k=ASNORM_K)

    results = {}
    for mid, cfg in locked.items():
        results[mid] = {
            "config": {k: cfg[k] for k in ("method", "margin", "nndr_max", "alpha", "tau", "hib", "locked_thresholds", "fixed_100_threshold")},
            "fixed_100_thr": {},
            "n_aware_thr": {},
        }
        for n_targets in TEST_N_GRID:
            fixed_rows, aware_rows, ms_list = [], [], []
            t_fixed = float(cfg["fixed_100_threshold"])
            t_aware = float(cfg["locked_thresholds"][str(n_targets)])
            for seed in TEST_SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(np.asarray(eligible, dtype=np.int32))
                stranger_pids = set(perm[:TEST_STRANGERS].tolist())
                known_pids = np.sort(perm[TEST_STRANGERS : TEST_STRANGERS + n_targets])
                known_set = set(known_pids.tolist())

                # Enroll 3 images per known ID from bounding_box_test/ (exclude -1 and 0000 already)
                e_idxs = []
                for pid in known_pids:
                    cands = np.where(g_pids == pid)[0].copy()
                    rng.shuffle(cands)
                    e_idxs.extend(cands[:ENROLL_PER_ID])
                e_arr = np.asarray(e_idxs)

                kq_arr = np.where(np.isin(q_pids, list(known_set)))[0]
                sq_arr = np.where(np.isin(q_pids, list(stranger_pids)))[0]
                all_q = np.concatenate([kq_arr, sq_arr])

                t1, t2, pred, hib, ms, valid_mask = score_partition_targets(
                    method=cfg["method"],
                    q_feats=q_feats[all_q],
                    e_feats=g_feats[e_arr],
                    e_pids=g_pids[e_arr],
                    unique_pids=known_pids,
                    q_cohort_mu=q_mu[all_q],
                    q_cohort_sd=q_sd[all_q],
                    cohort_vecs=cohort_vecs,
                    evm_alpha=float(cfg["alpha"]),
                    evm_tau=int(cfg["tau"]),
                    q_pids=q_pids[all_q],
                    q_cams=q_cams[all_q],
                    e_cams=g_cams[e_arr],
                )
                nk = len(kq_arr)
                kv = valid_mask[:nk]
                sv = valid_mask[nk:]
                k_corr = pred[:nk][kv] == q_pids[kq_arr][kv]
                fixed_rows.append(eval_with_rule(t1[:nk][kv], t2[:nk][kv], k_corr, t1[nk:][sv], t2[nk:][sv], t_fixed, hib, margin=float(cfg["margin"]), nndr_max=cfg["nndr_max"]))
                aware_rows.append(eval_with_rule(t1[:nk][kv], t2[:nk][kv], k_corr, t1[nk:][sv], t2[nk:][sv], t_aware, hib, margin=float(cfg["margin"]), nndr_max=cfg["nndr_max"]))
                ms_list.append(ms)

            results[mid]["fixed_100_thr"][str(n_targets)] = {"thr": t_fixed, "cpu_ms": round(float(np.mean(ms_list)), 4), "summary": summarize(fixed_rows)}
            results[mid]["n_aware_thr"][str(n_targets)] = {"thr": t_aware, "cpu_ms": round(float(np.mean(ms_list)), 4), "summary": summarize(aware_rows)}
            sf = results[mid]["fixed_100_thr"][str(n_targets)]["summary"]
            sa = results[mid]["n_aware_thr"][str(n_targets)]["summary"]
            print(
                f"  [POST-HOC] {mid:11s} N={n_targets:3d} | "
                f"fixed({t_fixed:.3f}): SA={sf['sa']['mean']*100:5.2f}% KR={sf['kr']['mean']*100:5.2f}% WN={sf['wn']['mean']*100:4.2f}% | "
                f"N-aware({t_aware:.3f}): SA={sa['sa']['mean']*100:5.2f}% KR={sa['kr']['mean']*100:5.2f}% WN={sa['wn']['mean']*100:4.2f}% J={sa['youden_j']['mean']:.3f}"
            )

    out = {
        "label": "POST-HOC OFFICIAL TEST EVALUATION (secondary to frozen-model Phase 5; same-ID same-camera masked)",
        "same_id_same_cam_masked": True,
        "computer": platform.node(),
        "seeds": TEST_SEEDS,
        "target_counts": TEST_N_GRID,
        "strangers": TEST_STRANGERS,
        "enroll_per_id": ENROLL_PER_ID,
        "val_config_source": str(VAL_OUT),
        "methods": results,
    }
    TEST_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[POST-HOC] Saved {TEST_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "posthoc"], required=True)
    args = parser.parse_args()
    if args.mode == "val":
        run_val_mode()
    else:
        run_posthoc_mode()


if __name__ == "__main__":
    main()
