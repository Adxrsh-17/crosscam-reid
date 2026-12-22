"""Unit tests for Market-1501 filename parsing, filtering, and metrics."""

import numpy as np
import pytest

from training.data import parse_filename
from training.evaluate import (
    OpenSetPools,
    calibrate_threshold,
    compute_open_set_metrics,
    cosine_distance_matrix,
    evaluate_closed_set,
)


def test_parse_filename_valid_and_special():
    assert parse_filename("0002_c1s1_000451_03.jpg") == (2, 1)
    assert parse_filename("0000_c6s3_012345_01.jpg") == (0, 6)
    assert parse_filename("-1_c2s1_000111_02.jpg") == (-1, 2)
    assert parse_filename("not_a_market_file.jpg") is None


def test_closed_set_drops_junk_and_same_cam_keeps_distractor():
    # Query 0: pid=1, cam=1
    # Gallery:
    #   0: pid=-1, cam=2 (junk, dist=0.00 -> MUST be ignored)
    #   1: pid=1,  cam=1 (same id & cam, dist=0.01 -> MUST be ignored)
    #   2: pid=0,  cam=2 (distractor, dist=0.10 -> MUST be KEPT, beats true match!)
    #   3: pid=1,  cam=2 (true match, dist=0.20 -> rank 2 after distractor)
    #   4: pid=1,  cam=3 (true match, dist=0.50 -> rank 3)
    dist_mat = np.array([[0.00, 0.01, 0.10, 0.20, 0.50]], dtype=np.float32)
    res = evaluate_closed_set(
        dist_mat,
        q_pids=[1],
        q_cams=[1],
        g_pids=[-1, 1, 0, 1, 1],
        g_cams=[2, 1, 2, 2, 3],
    )
    assert res.num_valid_queries == 1
    assert res.num_skipped_queries == 0
    # After filtering, ranked gallery pids are [0, 1, 1] -> matches [0, 1, 1].
    # Rank-1 is 0.0 (distractor 0000 beats true match!).
    # AP = (1/2 + 2/3) / 2 = 7/12.
    assert res.rank1 == pytest.approx(0.0)
    assert res.mAP == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)


def test_closed_set_perfect_match_after_same_cam_removal():
    dist_mat = np.array(
        [
            [0.05, 0.10, 0.40],
            [0.60, 0.15, 0.05],
        ],
        dtype=np.float32,
    )
    res = evaluate_closed_set(
        dist_mat,
        q_pids=[1, 2],
        q_cams=[1, 2],
        g_pids=[1, 2, 2],
        g_cams=[2, 1, 2],
    )
    # Query 0 (1,c1): gallery kept = [(1,c2)=0.05, (2,c1)=0.10, (2,c2)=0.40] -> R1=1, AP=1
    # Query 1 (2,c2): gallery kept = [(1,c2)=0.60, (2,c1)=0.15] (same cam dropped) -> R1=1, AP=1
    assert res.rank1 == pytest.approx(1.0)
    assert res.mAP == pytest.approx(1.0)


def test_closed_set_skips_query_with_no_cross_cam_positive():
    dist_mat = np.array([[0.01, 0.50]], dtype=np.float32)
    res = evaluate_closed_set(
        dist_mat,
        q_pids=[1],
        q_cams=[1],
        g_pids=[1, 2],
        g_cams=[1, 2],
    )
    assert res.num_valid_queries == 0
    assert res.num_skipped_queries == 1


def test_cosine_distance_matrix_values():
    q = np.array([[1.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    g = np.array([[2.0, 0.0], [0.0, -1.0]], dtype=np.float32)
    d = cosine_distance_matrix(q, g)
    assert d[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert d[0, 1] == pytest.approx(1.0, abs=1e-6)
    assert d[1, 0] == pytest.approx(1.0, abs=1e-6)
    assert d[1, 1] == pytest.approx(2.0, abs=1e-6)


def test_open_set_metrics_and_calibration():
    pools = OpenSetPools(
        known_best_distances=np.array([0.10, 0.20, 0.30, 0.60]),
        known_top1_correct=np.array([True, True, False, True]),
        stranger_best_distances=np.array([0.25, 0.40, 0.50, 0.80]),
        num_skipped_known_queries=0,
    )
    # Threshold 0.35:
    # - Strangers <= 0.35: [0.25] -> 1/4 = 0.25
    # - Known > 0.35: [0.60] -> 1/4 = 0.25
    # - Wrong name (accepted & incorrect): [0.30] -> 1/4 = 0.25
    m = compute_open_set_metrics(pools, threshold=0.35)
    assert m.strangers_accepted == pytest.approx(0.25)
    assert m.known_rejected == pytest.approx(0.25)
    assert m.wrong_name == pytest.approx(0.25)

    # Quantile calibration at 0.05 returns a valid float <= min or interpolated.
    t = calibrate_threshold(pools.stranger_best_distances, target_far=0.5)
    assert t == pytest.approx(0.45)
