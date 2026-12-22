"""Identity lifecycle regression tests against REID_BASE_URL (default http://127.0.0.1:8085).

Covers:
  - Workflow 1: Register and extend an identity (add images, verify count & retrieval)
  - Workflow 2: Replace existing enrolment (ID preserved, old embeddings gone)
  - Workflow 3: Duplicate image detection (exact SHA-256 skipped, count unchanged)
  - Workflow 4: Multi-identity isolation (modifying A does not affect B)
  - Workflow 5: Partial-success validation on add, atomic rollback on bad replace
  - Rename keeping internal ID, delete single image, delete identity
"""

from __future__ import annotations

import io
import os
import urllib.request

import httpx
import numpy as np
import pytest
from PIL import Image

BASE_URL = os.environ.get("REID_BASE_URL", "http://127.0.0.1:8085")


def _striped_png(seed: int, size: tuple[int, int] = (128, 256)) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 16):
        arr[y : y + 16, :, :] = rng.integers(0, 255, size=(1, 1, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _up() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _up(), reason=f"Service not running at {BASE_URL}")


def test_workflow_1_register_extend_and_duplicate():
    tag = f"lc-ext-{os.getpid()}"
    img1 = _striped_png(1001)
    img2 = _striped_png(1002)
    img3 = _striped_png(1003)

    # 1. Register with 2 images
    r = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": tag},
        files=[("images", ("1.png", img1, "image/png")), ("images", ("2.png", img2, "image/png"))],
        timeout=20,
    )
    assert r.status_code == 200
    tid = r.json()["id"]
    assert r.json()["count"] == 2

    # 2. Check existing-name detection returns target + images
    chk = httpx.post(f"{BASE_URL}/targets/check", data={"name": tag}, timeout=10)
    assert chk.status_code == 200
    assert chk.json()["exists"] is True
    assert chk.json()["matches"][0]["id"] == tid

    # 3. Attempting duplicate POST /targets returns 409 WITH existing_targets
    dup = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": tag},
        files=[("images", ("3.png", img3, "image/png"))],
        timeout=20,
    )
    assert dup.status_code == 409
    assert dup.json()["existing_targets"][0]["id"] == tid

    # 4. Add 1 duplicate + 1 new + 1 corrupt (partial success)
    add = httpx.post(
        f"{BASE_URL}/targets/{tid}/images",
        files=[
            ("images", ("dup1.png", img1, "image/png")),
            ("images", ("3.png", img3, "image/png")),
            ("images", ("bad.jpg", b"not-an-image", "image/jpeg")),
        ],
        timeout=20,
    )
    assert add.status_code == 200
    body = add.json()
    assert body["added"] == 1
    assert body["target"]["count"] == 3
    statuses = {s["filename"]: s["status"] for s in body["statuses"]}
    assert statuses["dup1.png"] == "duplicate"
    assert statuses["3.png"] == "registered"
    assert statuses["bad.jpg"] == "rejected"

    # Cleanup
    assert httpx.delete(f"{BASE_URL}/targets/{tid}", timeout=10).status_code == 200


def test_workflow_2_replace_preserves_id_and_atomic_rollback():
    tag = f"lc-rep-{os.getpid()}"
    old1 = _striped_png(2001)
    new1 = _striped_png(2002)

    r = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": tag},
        files=[("images", ("old1.png", old1, "image/png"))],
        timeout=20,
    )
    tid = r.json()["id"]

    # Bad replacement fails atomically; old image stays intact
    bad = httpx.put(
        f"{BASE_URL}/targets/{tid}/images",
        files=[("images", ("new1.png", new1, "image/png")), ("images", ("corrupt.jpg", b"bad", "image/jpeg"))],
        timeout=20,
    )
    assert bad.status_code == 400
    assert httpx.get(f"{BASE_URL}/targets/{tid}", timeout=10).json()["count"] == 1

    # Valid replacement keeps same ID & removes old embedding
    ok = httpx.put(
        f"{BASE_URL}/targets/{tid}/images",
        files=[("images", ("new1.png", new1, "image/png"))],
        timeout=20,
    )
    assert ok.status_code == 200
    assert ok.json()["target"]["id"] == tid
    assert ok.json()["target"]["count"] == 1
    assert ok.json()["removed_old"] == 1

    # Cleanup
    assert httpx.delete(f"{BASE_URL}/targets/{tid}", timeout=10).status_code == 200


def test_workflow_4_multi_identity_rename_and_single_image_delete():
    pid = os.getpid()
    a_name = f"lc-a-{pid}"
    b_name = f"lc-b-{pid}"
    img_a = _striped_png(3001)
    img_a2 = _striped_png(3002)
    img_b = _striped_png(3003)

    ra = httpx.post(f"{BASE_URL}/targets", data={"name": a_name}, files=[("images", ("a.png", img_a, "image/png"))], timeout=20).json()
    rb = httpx.post(f"{BASE_URL}/targets", data={"name": b_name}, files=[("images", ("b.png", img_b, "image/png"))], timeout=20).json()

    # Add image to A, rename A -> ID preserved, B completely untouched
    httpx.post(f"{BASE_URL}/targets/{ra['id']}/images", files=[("images", ("a2.png", img_a2, "image/png"))], timeout=20)
    renamed = httpx.patch(f"{BASE_URL}/targets/{ra['id']}", json={"name": f"{a_name}-renamed"}, timeout=10)
    assert renamed.status_code == 200
    assert renamed.json()["id"] == ra["id"]
    assert renamed.json()["count"] == 2

    # Delete one image from A
    img_id_to_del = renamed.json()["images"][0]["id"]
    after_del = httpx.delete(f"{BASE_URL}/targets/{ra['id']}/images/{img_id_to_del}", timeout=10)
    assert after_del.status_code == 200
    assert after_del.json()["count"] == 1

    # B is completely unchanged
    b_check = httpx.get(f"{BASE_URL}/targets/{rb['id']}", timeout=10).json()
    assert b_check["name"] == b_name
    assert b_check["count"] == 1

    # Cleanup
    httpx.delete(f"{BASE_URL}/targets/{ra['id']}", timeout=10)
    httpx.delete(f"{BASE_URL}/targets/{rb['id']}", timeout=10)
