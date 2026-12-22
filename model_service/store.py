"""SQLite-backed gallery store with per-image embeddings and exact cosine search."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


class DuplicateTargetError(ValueError):
    """Raised when enrolling a target name that already exists."""


class ModelVersionMismatchError(RuntimeError):
    """Raised when stored embeddings were produced by a different model version."""


class GalleryStore:
    """Persist targets, raw images, and separate per-image embeddings on disk."""

    def __init__(self, data_dir: Path, model_version: str) -> None:
        self.data_dir = data_dir
        self.images_dir = data_dir / "images"
        self.db_path = data_dir / "reid.db"
        self.model_version = model_version
        self._lock = threading.Lock()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._check_model_version()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS targets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    FOREIGN KEY (target_id) REFERENCES targets(id) ON DELETE CASCADE
                );
                """
            )

    def _check_model_version(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT model_version FROM embeddings;").fetchall()
        versions = [str(r["model_version"]) for r in rows]
        bad = [v for v in versions if v != self.model_version]
        if bad:
            raise ModelVersionMismatchError(
                f"Gallery contains embeddings from model version(s) {bad}, "
                f"but serving model is '{self.model_version}'. Refusing to mix versions."
            )

    def count_targets(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM targets;").fetchone()
        return int(row["cnt"])

    def add_target(
        self,
        name: str,
        items: List[Tuple[Image.Image, np.ndarray]],
    ) -> Dict[str, Any]:
        """Atomically save a target, its thumbnail images, and separate embeddings."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            try:
                with self._connect() as conn:
                    cur = conn.execute(
                        "INSERT INTO targets (name, created_at) VALUES (?, ?);",
                        (name, now),
                    )
                    target_id = int(cur.lastrowid)
                    target_dir = self.images_dir / str(target_id)
                    target_dir.mkdir(parents=True, exist_ok=True)

                    try:
                        for idx, (img, vec) in enumerate(items, start=1):
                            filename = f"{idx:02d}.jpg"
                            out_path = target_dir / filename
                            img.save(out_path, format="JPEG", quality=92)

                            vec_f32 = np.asarray(vec, dtype=np.float32)
                            conn.execute(
                                """
                                INSERT INTO embeddings (target_id, filename, model_version, vector, dim)
                                VALUES (?, ?, ?, ?, ?);
                                """,
                                (target_id, filename, self.model_version, vec_f32.tobytes(), int(vec_f32.shape[0])),
                            )
                    except Exception:
                        # Clean up written files if DB insert fails mid-way.
                        for p in target_dir.glob("*"):
                            p.unlink(missing_ok=True)
                        target_dir.rmdir()
                        raise
            except sqlite3.IntegrityError as exc:
                raise DuplicateTargetError(f"Target '{name}' already exists.") from exc

        return {"id": target_id, "name": name, "count": len(items)}

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Rank enrolled targets by MINIMUM cosine distance across each target's images.

        Exact NumPy dot product (matching evaluation).
        """
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT t.id AS target_id, t.name, e.filename, e.model_version, e.vector, e.dim
                    FROM embeddings e
                    JOIN targets t ON t.id = e.target_id
                    ORDER BY t.id, e.id;
                    """
                ).fetchall()

        if not rows:
            return []

        vecs = []
        meta = []
        for r in rows:
            if r["model_version"] != self.model_version:
                raise ModelVersionMismatchError(
                    f"Encountered embedding version '{r['model_version']}', expected '{self.model_version}'."
                )
            v = np.frombuffer(r["vector"], dtype=np.float32)
            vecs.append(v)
            meta.append((int(r["target_id"]), str(r["name"]), str(r["filename"])))

        mat = np.stack(vecs, axis=0)  # (N_imgs, D)
        q = np.asarray(query_vec, dtype=np.float32)
        dists = 1.0 - (mat @ q)  # cosine distance

        # Aggregate per target using MINIMUM distance (matches open-set calibration).
        best_by_target: Dict[int, Dict[str, Any]] = {}
        for (target_id, name, filename), dist in zip(meta, dists):
            d_val = float(dist)
            current = best_by_target.get(target_id)
            if current is None or d_val < current["distance"]:
                best_by_target[target_id] = {
                    "id": target_id,
                    "name": name,
                    "distance": round(d_val, 6),
                    "image_url": f"/images/{target_id}/{filename}",
                }

        ranked = sorted(best_by_target.values(), key=lambda item: item["distance"])
        return ranked[:top_k]

    def get_image_path(self, target_id: int, filename: str) -> Path:
        """Resolve a stored target image safely (prevents path traversal)."""
        safe_name = Path(filename).name
        if safe_name != filename or ".." in filename:
            raise FileNotFoundError("Invalid image path.")
        path = (self.images_dir / str(target_id) / safe_name).resolve()
        if not str(path).startswith(str(self.images_dir.resolve())):
            raise FileNotFoundError("Invalid image path.")
        if not path.is_file():
            raise FileNotFoundError("Image not found.")
        return path
