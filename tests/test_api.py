"""Comprehensive API integration tests against REID_BASE_URL (default http://127.0.0.1:8080).

Covers:
  - health endpoint shape
  - empty gallery (when run against a fresh gallery)
  - enrol, duplicate name (409), known match, stranger match
  - 0 images, 6 images, blank name
  - corrupt image bytes, text file renamed to .jpg
  - >8 MB single image (API JSON error)
  - >45 MB request body (nginx 413 JSON error)
  - EXIF-rotated JPEG
  - RGBA PNG with alpha channel

Run against Docker Compose:
    pytest -v tests/test_api.py
"""

from __future__ import annotations

import io
import os
import urllib.request

import httpx
import numpy as np
import pytest
from PIL import Image

BASE_URL = os.environ.get("REID_BASE_URL", "http://127.0.0.1:8080")


def _make_pattern_png(seed: int, mode: str = "RGB", size: tuple[int, int] = (128, 256)) -> bytes:
    """Create a deterministic high-contrast striped image so embeddings separate cleanly."""
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 16):
        arr[y : y + 16, :, :] = rng.integers(0, 255, size=(1, 1, 3), dtype=np.uint8)
    if mode == "RGBA":
        alpha = np.full((h, w, 1), 200, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=2)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _make_exif_rotated_jpeg(seed: int, orientation: int = 6) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(128, 256, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = orientation  # 274 = Orientation tag (6 = 90 deg CW)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _service_up() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _service_up(), reason=f"Service not running at {BASE_URL}")


def test_01_health_shape():
    r = httpx.get(f"{BASE_URL}/health", timeout=10)
    assert r.status_code == 200
    data = r.json()
    for key in ("status", "model_version", "distance_limit", "number_of_targets"):
        assert key in data


def test_02_empty_gallery_returns_new():
    h = httpx.get(f"{BASE_URL}/health", timeout=10).json()
    if h["number_of_targets"] != 0:
        pytest.skip(f"Gallery already has {h['number_of_targets']} target(s); run on fresh volume.")
    q = _make_pattern_png(1)
    r = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("q.png", q, "image/png")},
        timeout=20,
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "new"
    assert body["match"] is None
    assert body["distance"] is None
    assert body["top_matches"] == []


def test_03_enrol_duplicate_known_and_stranger():
    uid = os.getpid()
    name = f"api-test-known-{uid}"
    img_a = _make_pattern_png(uid)
    img_stranger = _make_pattern_png(uid + 99999)

    r_enrol = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": name},
        files=[("images", ("a.png", img_a, "image/png"))],
        timeout=20,
    )
    assert r_enrol.status_code == 200
    assert r_enrol.json()["name"] == name
    assert r_enrol.json()["count"] == 1

    # Duplicate name -> 409
    r_dup = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": name},
        files=[("images", ("a.png", img_a, "image/png"))],
        timeout=20,
    )
    assert r_dup.status_code == 409
    assert "error" in r_dup.json()

    # Exact same pattern -> known (distance ~ 0)
    r_known = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("q_known.png", img_a, "image/png")},
        timeout=20,
    )
    assert r_known.status_code == 200
    k = r_known.json()
    assert k["decision"] == "known"
    assert k["match"]["name"] == name
    assert k["distance"] <= k["threshold"]
    assert 1 <= len(k["top_matches"]) <= 5

    # Unrelated pattern -> valid response (reported honestly)
    r_stranger = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("q_stranger.png", img_stranger, "image/png")},
        timeout=20,
    )
    assert r_stranger.status_code == 200
    s = r_stranger.json()
    assert s["decision"] in ("known", "new")
    assert "distance" in s and "threshold" in s


def test_04_exif_rotation_and_rgba_png():
    uid = os.getpid()
    exif_jpg = _make_exif_rotated_jpeg(202, orientation=6)
    rgba_png = _make_pattern_png(303, mode="RGBA")

    r_enrol = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": f"api-test-formats-{uid}"},
        files=[
            ("images", ("exif.jpg", exif_jpg, "image/jpeg")),
            ("images", ("alpha.png", rgba_png, "image/png")),
        ],
        timeout=20,
    )
    assert r_enrol.status_code == 200
    assert r_enrol.json()["count"] == 2


def test_05_blank_name_zero_and_six_images():
    img = _make_pattern_png(404)

    # Blank name
    r_blank = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": "   "},
        files=[("images", ("a.png", img, "image/png"))],
        timeout=10,
    )
    assert r_blank.status_code == 400
    assert "error" in r_blank.json()

    # 0 images
    r_zero = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": "zero-imgs"},
        timeout=10,
    )
    assert r_zero.status_code == 400
    assert "error" in r_zero.json()

    # 6 images (> max 5)
    six = [("images", (f"{i}.png", img, "image/png")) for i in range(6)]
    r_six = httpx.post(
        f"{BASE_URL}/targets",
        data={"name": "six-imgs"},
        files=six,
        timeout=10,
    )
    assert r_six.status_code == 400
    assert "error" in r_six.json()


def test_06_corrupt_and_text_renamed_to_jpg():
    # Corrupt truncated PNG header
    r_corrupt = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("corrupt.png", b"\x89PNG\r\n\x1a\nbadbytes", "image/png")},
        timeout=10,
    )
    assert r_corrupt.status_code == 400
    assert "error" in r_corrupt.json()

    # Plain text renamed to .jpg
    r_txt = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("not_an_image.jpg", b"hello this is plain text", "image/jpeg")},
        timeout=10,
    )
    assert r_txt.status_code == 400
    assert "error" in r_txt.json()


def test_07_size_limits_api_and_nginx_json():
    # > 8 MB single file -> API returns 400 JSON
    oversized_api = b"x" * (9 * 1024 * 1024)
    r_api = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("big.jpg", oversized_api, "image/jpeg")},
        timeout=30,
    )
    assert r_api.status_code == 400
    assert "error" in r_api.json()

    # > 45 MB request body -> nginx returns 413 JSON
    oversized_nginx = b"x" * (46 * 1024 * 1024)
    r_nginx = httpx.post(
        f"{BASE_URL}/identify",
        files={"image": ("huge.jpg", oversized_nginx, "image/jpeg")},
        timeout=60,
    )
    assert r_nginx.status_code == 413
    assert "error" in r_nginx.json()
