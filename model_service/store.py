"""SQLite-backed gallery store with full identity lifecycle management.

Stores per-image embeddings (never averaged), SHA-256 hashes for exact duplicate
detection, audit history, and transactional add/replace/rename/delete operations.
Exact NumPy cosine dot product + minimum distance per target matches calibration.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


class DuplicateTargetError(ValueError):
    """Raised when creating/renaming to a target name that already exists."""


class TargetNotFoundError(LookupError):
    """Raised when a target or image ID does not exist."""


class ModelVersionMismatchError(RuntimeError):
    """Raised when stored embeddings were produced by a different model version."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class GalleryStore:
    """Persist targets, images, separate embeddings, and audit history safely."""

    NEAR_DUP_COSINE_DIST = 0.05

    def __init__(self, data_dir: Path, model_version: str) -> None:
        self.data_dir = data_dir
        self.images_dir = data_dir / "images"
        self.db_path = data_dir / "reid.db"
        self.model_version = model_version
        self._lock = threading.Lock()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._cache_mat: Optional[np.ndarray] = None
        self._cache_meta: List[Tuple[int, str, str]] = []
        self._cache_dirty: bool = True
        self._cache_db_counter: int = -1
        self._cache_loads: int = 0
        self._init_db()
        self._check_model_version()
        with self._lock:
            self._reload_cache()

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
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    sha256 TEXT,
                    FOREIGN KEY (target_id) REFERENCES targets(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe additive migrations for existing volumes created by earlier versions.
            t_cols = {r["name"] for r in conn.execute("PRAGMA table_info(targets);").fetchall()}
            if "updated_at" not in t_cols:
                conn.execute("ALTER TABLE targets ADD COLUMN updated_at TEXT;")
            e_cols = {r["name"] for r in conn.execute("PRAGMA table_info(embeddings);").fetchall()}
            if "sha256" not in e_cols:
                conn.execute("ALTER TABLE embeddings ADD COLUMN sha256 TEXT;")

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

    def _log_event(self, conn: sqlite3.Connection, target_id: int, action: str, detail: str) -> None:
        conn.execute(
            "INSERT INTO audit_events (target_id, action, detail, created_at) VALUES (?, ?, ?, ?);",
            (target_id, action, detail, _now_iso()),
        )

    def _build_target_dict(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        tid = int(row["id"])
        img_rows = conn.execute(
            "SELECT id, filename, sha256, model_version FROM embeddings WHERE target_id = ? ORDER BY id;",
            (tid,),
        ).fetchall()
        evt_rows = conn.execute(
            "SELECT action, detail, created_at FROM audit_events WHERE target_id = ? ORDER BY id DESC LIMIT 10;",
            (tid,),
        ).fetchall()
        images = [
            {
                "id": int(ir["id"]),
                "filename": str(ir["filename"]),
                "image_url": f"/images/{tid}/{ir['filename']}",
                "sha256": str(ir["sha256"] or ""),
                "model_version": str(ir["model_version"]),
            }
            for ir in img_rows
        ]
        history = [
            {"action": str(er["action"]), "detail": str(er["detail"]), "created_at": str(er["created_at"])}
            for er in evt_rows
        ]
        return {
            "id": tid,
            "name": str(row["name"]),
            "count": len(images),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"] or row["created_at"]),
            "images": images,
            "history": history,
        }

    def count_targets(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM targets;").fetchone()
        return int(row["cnt"])

    def list_targets(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, name, created_at, updated_at FROM targets ORDER BY id DESC;").fetchall()
            return [self._build_target_dict(conn, r) for r in rows]

    def get_target(self, target_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                (target_id,),
            ).fetchone()
            return self._build_target_dict(conn, row) if row else None

    def find_by_name(self, name: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at, updated_at FROM targets WHERE name = ? COLLATE NOCASE;",
                (name.strip(),),
            ).fetchall()
            return [self._build_target_dict(conn, r) for r in rows]

    def add_target(
        self,
        name: str,
        items: List[Tuple[Image.Image, np.ndarray, str]],
    ) -> Dict[str, Any]:
        """Atomically create a new target, saving images & separate embeddings."""
        now = _now_iso()
        with self._lock:
            written_paths: List[Path] = []
            try:
                with self._connect() as conn:
                    cur = conn.execute(
                        "INSERT INTO targets (name, created_at, updated_at) VALUES (?, ?, ?);",
                        (name, now, now),
                    )
                    target_id = int(cur.lastrowid)
                    target_dir = self.images_dir / str(target_id)
                    target_dir.mkdir(parents=True, exist_ok=True)

                    seen_hashes = set()
                    saved_count = 0
                    for img, vec, sha in items:
                        if sha and sha in seen_hashes:
                            continue
                        seen_hashes.add(sha)
                        filename = f"{uuid.uuid4().hex[:12]}.jpg"
                        out_path = target_dir / filename
                        img.save(out_path, format="JPEG", quality=92)
                        written_paths.append(out_path)
                        vec_f32 = np.asarray(vec, dtype=np.float32)
                        conn.execute(
                            """
                            INSERT INTO embeddings (target_id, filename, model_version, vector, dim, sha256)
                            VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (target_id, filename, self.model_version, vec_f32.tobytes(), int(vec_f32.shape[0]), sha),
                        )
                        saved_count += 1

                    self._log_event(conn, target_id, "created", f"Created with {saved_count} image(s).")
            except sqlite3.IntegrityError as exc:
                for p in written_paths:
                    p.unlink(missing_ok=True)
                raise DuplicateTargetError(f"Target '{name}' already exists.") from exc
            except Exception:
                for p in written_paths:
                    p.unlink(missing_ok=True)
                raise
            self._invalidate_cache()

        return {"id": target_id, "name": name, "count": saved_count}

    def add_images(
        self,
        target_id: int,
        items: List[Tuple[str, Image.Image, np.ndarray, str]],
    ) -> Dict[str, Any]:
        """Append new images to an existing target with exact & near-duplicate detection."""
        with self._lock:
            written_paths: List[Path] = []
            statuses: List[Dict[str, Any]] = []
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                        (target_id,),
                    ).fetchone()
                    if not row:
                        raise TargetNotFoundError(f"Target ID {target_id} not found.")

                    existing = conn.execute(
                        "SELECT sha256, vector FROM embeddings WHERE target_id = ?;",
                        (target_id,),
                    ).fetchall()
                    known_hashes = {str(r["sha256"]) for r in existing if r["sha256"]}
                    known_vecs = [np.frombuffer(r["vector"], dtype=np.float32) for r in existing]

                    target_dir = self.images_dir / str(target_id)
                    target_dir.mkdir(parents=True, exist_ok=True)
                    added = 0

                    for orig_name, img, vec, sha in items:
                        if sha and sha in known_hashes:
                            statuses.append({"filename": orig_name, "status": "duplicate", "warning": "Exact duplicate already enrolled."})
                            continue

                        vec_f32 = np.asarray(vec, dtype=np.float32)
                        near_dup = False
                        min_dist = None
                        if known_vecs:
                            mat = np.stack(known_vecs, axis=0)
                            min_dist = float(np.min(1.0 - (mat @ vec_f32)))
                            if min_dist < self.NEAR_DUP_COSINE_DIST:
                                near_dup = True

                        filename = f"{uuid.uuid4().hex[:12]}.jpg"
                        out_path = target_dir / filename
                        img.save(out_path, format="JPEG", quality=92)
                        written_paths.append(out_path)
                        conn.execute(
                            """
                            INSERT INTO embeddings (target_id, filename, model_version, vector, dim, sha256)
                            VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (target_id, filename, self.model_version, vec_f32.tobytes(), int(vec_f32.shape[0]), sha),
                        )
                        known_hashes.add(sha)
                        known_vecs.append(vec_f32)
                        added += 1
                        statuses.append({
                            "filename": orig_name,
                            "status": "registered",
                            "warning": (
                                f"Near-duplicate detected (cosine distance {min_dist:.4f} < {self.NEAR_DUP_COSINE_DIST})."
                                if near_dup and min_dist is not None
                                else None
                            ),
                        })

                    conn.execute("UPDATE targets SET updated_at = ? WHERE id = ?;", (_now_iso(), target_id))
                    self._log_event(conn, target_id, "images_added", f"Added {added} image(s) ({len(items) - added} duplicate skipped).")
                    updated = conn.execute(
                        "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                        (target_id,),
                    ).fetchone()
                    target_dict = self._build_target_dict(conn, updated)
            except Exception:
                for p in written_paths:
                    p.unlink(missing_ok=True)
                raise
            self._invalidate_cache()

        return {"target": target_dict, "added": added, "statuses": statuses}

    def replace_images(
        self,
        target_id: int,
        items: List[Tuple[str, Image.Image, np.ndarray, str]],
    ) -> Dict[str, Any]:
        """Atomically replace all images/embeddings for a target, preserving its ID."""
        with self._lock:
            written_paths: List[Path] = []
            old_paths: List[Path] = []
            statuses: List[Dict[str, Any]] = []
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT id, name FROM targets WHERE id = ?;",
                        (target_id,),
                    ).fetchone()
                    if not row:
                        raise TargetNotFoundError(f"Target ID {target_id} not found.")

                    old_rows = conn.execute(
                        "SELECT filename FROM embeddings WHERE target_id = ?;",
                        (target_id,),
                    ).fetchall()
                    target_dir = self.images_dir / str(target_id)
                    target_dir.mkdir(parents=True, exist_ok=True)
                    old_paths = [target_dir / str(r["filename"]) for r in old_rows]

                    # Remove old embedding rows inside the transaction; only delete files after commit.
                    conn.execute("DELETE FROM embeddings WHERE target_id = ?;", (target_id,))

                    seen_hashes = set()
                    saved = 0
                    for orig_name, img, vec, sha in items:
                        if sha and sha in seen_hashes:
                            statuses.append({"filename": orig_name, "status": "duplicate", "warning": "Duplicate within replacement batch."})
                            continue
                        seen_hashes.add(sha)
                        filename = f"{uuid.uuid4().hex[:12]}.jpg"
                        out_path = target_dir / filename
                        img.save(out_path, format="JPEG", quality=92)
                        written_paths.append(out_path)
                        vec_f32 = np.asarray(vec, dtype=np.float32)
                        conn.execute(
                            """
                            INSERT INTO embeddings (target_id, filename, model_version, vector, dim, sha256)
                            VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (target_id, filename, self.model_version, vec_f32.tobytes(), int(vec_f32.shape[0]), sha),
                        )
                        saved += 1
                        statuses.append({"filename": orig_name, "status": "registered", "warning": None})

                    conn.execute("UPDATE targets SET updated_at = ? WHERE id = ?;", (_now_iso(), target_id))
                    self._log_event(conn, target_id, "images_replaced", f"Replaced gallery with {saved} image(s) (removed {len(old_paths)} old).")
                    updated = conn.execute(
                        "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                        (target_id,),
                    ).fetchone()
                    target_dict = self._build_target_dict(conn, updated)
            except Exception:
                for p in written_paths:
                    p.unlink(missing_ok=True)
                raise

            # Clean up obsolete files only AFTER SQLite transaction committed cleanly.
            for p in old_paths:
                p.unlink(missing_ok=True)
            self._invalidate_cache()

        return {"target": target_dict, "replaced_with": saved, "removed_old": len(old_paths), "statuses": statuses}

    def rename_target(self, target_id: int, new_name: str) -> Dict[str, Any]:
        clean = new_name.strip()
        if not clean:
            raise ValueError("Target name must not be blank.")
        with self._lock:
            try:
                with self._connect() as conn:
                    row = conn.execute("SELECT id, name FROM targets WHERE id = ?;", (target_id,)).fetchone()
                    if not row:
                        raise TargetNotFoundError(f"Target ID {target_id} not found.")
                    old_name = str(row["name"])
                    conn.execute(
                        "UPDATE targets SET name = ?, updated_at = ? WHERE id = ?;",
                        (clean, _now_iso(), target_id),
                    )
                    self._log_event(conn, target_id, "renamed", f"Renamed '{old_name}' -> '{clean}'.")
                    updated = conn.execute(
                        "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                        (target_id,),
                    ).fetchone()
                    self._invalidate_cache()
                    return self._build_target_dict(conn, updated)
            except sqlite3.IntegrityError as exc:
                raise DuplicateTargetError(f"Target name '{clean}' already exists.") from exc

    def delete_image(self, target_id: int, image_id: int) -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT filename FROM embeddings WHERE id = ? AND target_id = ?;",
                    (image_id, target_id),
                ).fetchone()
                if not row:
                    raise TargetNotFoundError(f"Image ID {image_id} not found for target {target_id}.")
                filename = str(row["filename"])
                conn.execute("DELETE FROM embeddings WHERE id = ?;", (image_id,))
                conn.execute("UPDATE targets SET updated_at = ? WHERE id = ?;", (_now_iso(), target_id))
                self._log_event(conn, target_id, "image_deleted", f"Deleted image {filename}.")
                t_row = conn.execute(
                    "SELECT id, name, created_at, updated_at FROM targets WHERE id = ?;",
                    (target_id,),
                ).fetchone()
                target_dict = self._build_target_dict(conn, t_row)
            (self.images_dir / str(target_id) / filename).unlink(missing_ok=True)
            self._invalidate_cache()
        return target_dict

    def delete_target(self, target_id: int) -> None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT id FROM targets WHERE id = ?;", (target_id,)).fetchone()
                if not row:
                    raise TargetNotFoundError(f"Target ID {target_id} not found.")
                conn.execute("DELETE FROM targets WHERE id = ?;", (target_id,))
                conn.execute("DELETE FROM audit_events WHERE target_id = ?;", (target_id,))
            target_dir = self.images_dir / str(target_id)
            if target_dir.is_dir():
                for p in target_dir.glob("*"):
                    p.unlink(missing_ok=True)
                target_dir.rmdir()
            self._invalidate_cache()

    def _read_db_change_counter(self) -> int:
        """Read SQLite's 4-byte file change counter (offset 24) to detect external writes."""
        try:
            with self.db_path.open("rb") as f:
                f.seek(24)
                raw = f.read(4)
            return int.from_bytes(raw, "big") if len(raw) == 4 else -1
        except OSError:
            return -1

    def _invalidate_cache(self) -> None:
        """Mark the in-memory matrix stale; callers must hold self._lock."""
        self._cache_dirty = True

    def _reload_cache(self) -> None:
        """Load all embeddings from SQLite into one contiguous float32 matrix.

        Callers must hold self._lock. Replaces matrix and metadata together so
        readers holding a snapshot reference never observe a partial update.
        """
        counter = self._read_db_change_counter()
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
            mat: Optional[np.ndarray] = None
            meta: List[Tuple[int, str, str]] = []
        else:
            vecs = []
            meta = []
            for r in rows:
                if r["model_version"] != self.model_version:
                    raise ModelVersionMismatchError(
                        f"Encountered embedding version '{r['model_version']}', expected '{self.model_version}'."
                    )
                vecs.append(np.frombuffer(r["vector"], dtype=np.float32))
                meta.append((int(r["target_id"]), str(r["name"]), str(r["filename"])))
            mat = np.stack(vecs, axis=0)

        self._cache_mat = mat
        self._cache_meta = meta
        self._cache_db_counter = counter
        self._cache_dirty = False
        self._cache_loads += 1

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Rank enrolled targets by MINIMUM cosine distance across each target's images."""
        with self._lock:
            if self._cache_dirty or self._read_db_change_counter() != self._cache_db_counter:
                self._reload_cache()
            mat = self._cache_mat
            meta = self._cache_meta

        if mat is None or not meta:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        dists = 1.0 - (mat @ q)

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

        return sorted(best_by_target.values(), key=lambda item: item["distance"])[:top_k]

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
