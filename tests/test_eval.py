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


def test_open_set_threshold_boundary_is_inclusive():
    """Exact equality (distance == threshold) must be accepted (<=, not <)."""
    pools = OpenSetPools(
        known_best_distances=np.array([0.4340]),
        known_top1_correct=np.array([True]),
        stranger_best_distances=np.array([0.4340]),
        num_skipped_known_queries=0,
    )
    m = compute_open_set_metrics(pools, threshold=0.4340)
    assert m.strangers_accepted == pytest.approx(1.0)
    assert m.known_rejected == pytest.approx(0.0)
    assert m.wrong_name == pytest.approx(0.0)


def test_store_rejects_mismatched_model_version(tmp_path):
    """GalleryStore must reject mixed model versions on startup and during search."""
    import sqlite3
    import sys
    from pathlib import Path
    from PIL import Image

    ms_dir = str(Path(__file__).resolve().parent.parent / "model_service")
    if ms_dir not in sys.path:
        sys.path.insert(0, ms_dir)
    from store import GalleryStore, ModelVersionMismatchError

    store_v1 = GalleryStore(tmp_path, model_version="model_v1")
    img = Image.new("RGB", (128, 256), (120, 60, 40))
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    store_v1.add_target("person_a", [(img, vec, "abc123")])

    # Startup check must refuse a different model version.
    with pytest.raises(ModelVersionMismatchError):
        GalleryStore(tmp_path, model_version="model_v2")

    # Search-time check must also catch a mismatched row even on an already-open store.
    conn = sqlite3.connect(str(tmp_path / "reid.db"))
    conn.execute("UPDATE embeddings SET model_version = 'model_v2';")
    conn.commit()
    conn.close()
    with pytest.raises(ModelVersionMismatchError):
        store_v1.search(vec, top_k=5)


def test_store_embedding_cache_consistency_and_restart(tmp_path):
    """In-memory cache skips SQLite reloads on repeated searches and stays exact after mutations."""
    import sys
    from pathlib import Path
    from PIL import Image

    ms_dir = str(Path(__file__).resolve().parent.parent / "model_service")
    if ms_dir not in sys.path:
        sys.path.insert(0, ms_dir)
    from store import GalleryStore

    def unit(dim_idx: int) -> np.ndarray:
        v = np.zeros(512, dtype=np.float32)
        v[dim_idx] = 1.0
        return v

    def mix(a: int, b: int, wa: float) -> np.ndarray:
        v = np.zeros(512, dtype=np.float32)
        v[a] = wa
        v[b] = np.sqrt(1.0 - wa * wa)
        return v

    img = Image.new("RGB", (64, 128), (90, 90, 90))
    st = GalleryStore(tmp_path, model_version="model_v1")
    assert st._cache_loads == 1

    # Enrol alice (close to dim 0) and bob (dim 1)
    a = st.add_target("alice", [(img, mix(0, 1, 0.9), "sha_a1")])
    b = st.add_target("bob", [(img, unit(1), "sha_b1")])
    q = unit(0)

    first = st.search(q, top_k=5)
    assert st._cache_loads == 2
    assert first[0]["id"] == a["id"] and first[0]["name"] == "alice"
    assert first[0]["distance"] == pytest.approx(0.1, abs=1e-6)

    # Repeated searches must hit memory cache without reloading SQLite
    for _ in range(5):
        assert st.search(q, top_k=5) == first
    assert st._cache_loads == 2

    # Must match a fresh store opened from disk
    assert first == GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5)

    # Add an exact match image to bob -> bob immediately becomes top-1
    st.add_images(b["id"], [("bob_exact.jpg", img, q, "sha_b2")])
    after_add = st.search(q, top_k=5)
    assert after_add[0]["id"] == b["id"] and after_add[0]["distance"] == pytest.approx(0.0, abs=1e-6)
    assert after_add == GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5)

    # Replace bob's images with dim 2 -> old dim-0 embedding is gone, alice wins again
    st.replace_images(b["id"], [("bob_new.jpg", img, unit(2), "sha_b3")])
    after_replace = st.search(q, top_k=5)
    assert after_replace[0]["id"] == a["id"]
    assert after_replace[1]["id"] == b["id"] and after_replace[1]["distance"] == pytest.approx(1.0, abs=1e-6)
    assert after_replace == GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5)

    # Rename alice -> search immediately reflects new name with same ID
    st.rename_target(a["id"], "alice_renamed")
    after_rename = st.search(q, top_k=5)
    assert after_rename[0]["id"] == a["id"] and after_rename[0]["name"] == "alice_renamed"
    assert after_rename == GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5)

    # Delete alice's only image -> only bob remains in search results
    alice_img_id = st.get_target(a["id"])["images"][0]["id"]
    st.delete_image(a["id"], alice_img_id)
    after_del_img = st.search(q, top_k=5)
    assert [m["id"] for m in after_del_img] == [b["id"]]
    assert after_del_img == GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5)

    # Restart simulation -> persisted bob is immediately served from fresh store
    restarted = GalleryStore(tmp_path, model_version="model_v1")
    assert restarted.search(q, top_k=5) == after_del_img

    # Delete bob -> gallery empty
    st.delete_target(b["id"])
    assert st.search(q, top_k=5) == []
    assert GalleryStore(tmp_path, model_version="model_v1").search(q, top_k=5) == []

