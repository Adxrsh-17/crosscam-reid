"""Closed-set (Rank-1, mAP) and open-set re-identification evaluation.

All features are expected to be L2-normalised float32 arrays of shape (N, D).
Distance is cosine distance: ``1.0 - dot(a, b)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def l2_normalize(features: np.ndarray) -> np.ndarray:
    """L2-normalise rows of a 2D feature array."""
    feats = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return feats / norms


def cosine_distance_matrix(query_feats: np.ndarray, gallery_feats: np.ndarray) -> np.ndarray:
    """Return pairwise cosine distance matrix of shape (num_query, num_gallery)."""
    q = l2_normalize(query_feats)
    g = l2_normalize(gallery_feats)
    return 1.0 - (q @ g.T)


@dataclass(frozen=True)
class ClosedSetResult:
    rank1: float
    mAP: float
    num_valid_queries: int
    num_skipped_queries: int


def evaluate_closed_set(
    dist_mat: np.ndarray,
    q_pids: Sequence[int],
    q_cams: Sequence[int],
    g_pids: Sequence[int],
    g_cams: Sequence[int],
) -> ClosedSetResult:
    """Compute Rank-1 and mAP using Market-1501 filtering rules.

    For each query:
      - Drop gallery images with ``pid == -1`` (junk).
      - Drop gallery images with ``pid == q_pid and cam == q_cam`` (same camera).
      - Keep distractor images with ``pid == 0`` in the gallery.
    """
    q_pids_arr = np.asarray(q_pids, dtype=np.int64)
    q_cams_arr = np.asarray(q_cams, dtype=np.int64)
    g_pids_arr = np.asarray(g_pids, dtype=np.int64)
    g_cams_arr = np.asarray(g_cams, dtype=np.int64)

    num_q = dist_mat.shape[0]
    rank1_hits = 0
    aps: List[float] = []
    skipped = 0

    for i in range(num_q):
        q_pid = q_pids_arr[i]
        q_cam = q_cams_arr[i]

        # Remove junk (-1) and same-ID same-camera entries; keep distractors (0).
        remove = (g_pids_arr == -1) | ((g_pids_arr == q_pid) & (g_cams_arr == q_cam))
        keep = ~remove

        valid_pids = g_pids_arr[keep]
        valid_dists = dist_mat[i, keep]

        matches = (valid_pids == q_pid).astype(np.int32)
        num_rel = int(matches.sum())
        if num_rel == 0:
            skipped += 1
            continue

        order = np.argsort(valid_dists, kind="stable")
        ranked = matches[order]

        if ranked[0] == 1:
            rank1_hits += 1

        # Precision at each rank where a true match appears, averaged over all true matches.
        hit_ranks = np.flatnonzero(ranked) + 1  # 1-indexed
        precisions = np.arange(1, num_rel + 1, dtype=np.float64) / hit_ranks
        aps.append(float(precisions.mean()))

    valid = len(aps)
    if valid == 0:
        return ClosedSetResult(rank1=0.0, mAP=0.0, num_valid_queries=0, num_skipped_queries=skipped)

    return ClosedSetResult(
        rank1=rank1_hits / valid,
        mAP=float(np.mean(aps)),
        num_valid_queries=valid,
        num_skipped_queries=skipped,
    )


def build_val_query_gallery_indices(
    pids: Sequence[int],
    cams: Sequence[int],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select one image per (ID, camera) as query; remaining images become gallery."""
    rng = np.random.default_rng(seed)
    by_id_cam: Dict[Tuple[int, int], List[int]] = {}
    for idx, (pid, cam) in enumerate(zip(pids, cams)):
        by_id_cam.setdefault((int(pid), int(cam)), []).append(idx)

    query_idx: List[int] = []
    gallery_idx: List[int] = []
    for key in sorted(by_id_cam.keys()):
        indices = list(by_id_cam[key])
        if len(indices) == 1:
            # Keep singletons in gallery so we don't starve other cameras of matches.
            gallery_idx.extend(indices)
            continue
        pick_pos = int(rng.integers(0, len(indices)))
        query_idx.append(indices[pick_pos])
        for pos, idx in enumerate(indices):
            if pos != pick_pos:
                gallery_idx.append(idx)

    return np.asarray(query_idx, dtype=np.int64), np.asarray(gallery_idx, dtype=np.int64)


@dataclass(frozen=True)
class OpenSetPools:
    """Pooled best distances and top-1 correctness across open-set partitions."""

    known_best_distances: np.ndarray
    known_top1_correct: np.ndarray
    stranger_best_distances: np.ndarray
    num_skipped_known_queries: int


@dataclass(frozen=True)
class OpenSetMetrics:
    threshold: float
    strangers_accepted: float
    known_rejected: float
    wrong_name: float
    num_stranger_queries: int
    num_known_queries: int


def run_open_set_partitions(
    dist_mat: np.ndarray,
    pids: Sequence[int],
    cams: Sequence[int],
    n_enrolled: int = 100,
    n_strangers: int = 50,
    enroll_per_id: int = 3,
    num_partitions: int = 20,
    seed: int = 42,
) -> OpenSetPools:
    """Simulate the serving rule across random known/stranger identity partitions.

    For each partition:
      1. Randomly choose ``n_enrolled`` known IDs and ``n_strangers`` stranger IDs.
      2. Enrol up to ``enroll_per_id`` images per known ID.
      3. Remaining images of known IDs are known queries; all images of stranger IDs
         are stranger queries.
      4. Distance from query to a target = minimum over that target's enrolled images,
         excluding any enrolment image from the query's own camera.
      5. Skip a known query if excluding its camera removes all images of its true target.
    """
    pids_arr = np.asarray(pids, dtype=np.int64)
    cams_arr = np.asarray(cams, dtype=np.int64)

    by_pid: Dict[int, np.ndarray] = {}
    for pid in sorted({int(p) for p in pids_arr if p > 0}):
        by_pid[pid] = np.flatnonzero(pids_arr == pid)

    all_pids = sorted(by_pid.keys())
    if n_enrolled + n_strangers > len(all_pids):
        raise ValueError(
            f"Requested {n_enrolled}+{n_strangers} IDs, but only {len(all_pids)} available."
        )

    rng = np.random.default_rng(seed)
    known_dists: List[float] = []
    known_correct: List[bool] = []
    stranger_dists: List[float] = []
    skipped_known = 0

    for _ in range(num_partitions):
        perm = rng.permutation(all_pids)
        enrolled_pids = [int(p) for p in perm[:n_enrolled]]
        stranger_pids = [int(p) for p in perm[n_enrolled : n_enrolled + n_strangers]]

        enrolled_indices: List[int] = []
        known_query_indices: List[int] = []

        for pid in enrolled_pids:
            idxs = by_pid[pid].copy()
            rng.shuffle(idxs)
            k = min(enroll_per_id, len(idxs))
            enrolled_indices.extend(int(i) for i in idxs[:k])
            known_query_indices.extend(int(i) for i in idxs[k:])

        stranger_query_indices: List[int] = []
        for pid in stranger_pids:
            stranger_query_indices.extend(int(i) for i in by_pid[pid])

        g_idx = np.asarray(enrolled_indices, dtype=np.int64)
        g_pids = pids_arr[g_idx]
        g_cams = cams_arr[g_idx]

        # Known queries
        for qi in known_query_indices:
            q_pid = pids_arr[qi]
            q_cam = cams_arr[qi]
            valid = g_cams != q_cam
            if not np.any(valid & (g_pids == q_pid)):
                skipped_known += 1
                continue
            d = dist_mat[qi, g_idx[valid]]
            best_pos = int(np.argmin(d))
            known_dists.append(float(d[best_pos]))
            known_correct.append(bool(g_pids[valid][best_pos] == q_pid))

        # Stranger queries
        for qi in stranger_query_indices:
            q_cam = cams_arr[qi]
            valid = g_cams != q_cam
            if not np.any(valid):
                continue
            d = dist_mat[qi, g_idx[valid]]
            stranger_dists.append(float(np.min(d)))

    return OpenSetPools(
        known_best_distances=np.asarray(known_dists, dtype=np.float64),
        known_top1_correct=np.asarray(known_correct, dtype=bool),
        stranger_best_distances=np.asarray(stranger_dists, dtype=np.float64),
        num_skipped_known_queries=skipped_known,
    )


def compute_open_set_metrics(
    pools: OpenSetPools,
    threshold: float,
) -> OpenSetMetrics:
    """Apply a fixed distance threshold (accept if ``best_distance <= threshold``)."""
    stranger_accept = pools.stranger_best_distances <= threshold
    known_accept = pools.known_best_distances <= threshold
    known_reject = ~known_accept
    wrong_name = known_accept & (~pools.known_top1_correct)

    return OpenSetMetrics(
        threshold=float(threshold),
        strangers_accepted=float(np.mean(stranger_accept)) if len(stranger_accept) else 0.0,
        known_rejected=float(np.mean(known_reject)) if len(known_reject) else 0.0,
        wrong_name=float(np.mean(wrong_name)) if len(wrong_name) else 0.0,
        num_stranger_queries=int(len(stranger_accept)),
        num_known_queries=int(len(known_reject)),
    )


def calibrate_threshold(
    stranger_best_distances: np.ndarray,
    target_far: float = 0.05,
) -> float:
    """Choose distance threshold at the ``target_far`` quantile of stranger best distances."""
    return float(np.quantile(stranger_best_distances, target_far))
