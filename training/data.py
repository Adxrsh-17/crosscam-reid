"""Market-1501 dataset parser and identity split helper.

Reads the dataset root from the ``MARKET1501_DIR`` environment variable
(or an explicit path passed to the functions).

Market-1501 filename convention:
    ``0002_c1s1_000451_03.jpg`` -> person_id=2, camera_id=1
    ``-1_c1s1_000451_03.jpg``   -> junk image (always dropped)
    ``0000_c1s1_000451_03.jpg`` -> distractor (dropped from train/val, kept in test gallery)
"""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

PATTERN = re.compile(r"^(-1|\d{4})_c(\d)s\d+_\d+_\d+.*\.jpg$")

ENV_VAR = "MARKET1501_DIR"


@dataclass(frozen=True)
class Sample:
    """One parsed Market-1501 image record."""

    path: Path
    pid: int
    camid: int


def get_dataset_dir(explicit: Optional[str | Path] = None) -> Path:
    """Resolve the Market-1501 root directory from arg or MARKET1501_DIR."""
    raw = str(explicit) if explicit is not None else os.environ.get(ENV_VAR, "")
    if not raw.strip():
        raise EnvironmentError(
            f"{ENV_VAR} is not set. Point it to the Market-1501-v15.09.15 folder "
            "containing bounding_box_train/, bounding_box_test/, and query/."
        )
    root = Path(raw).expanduser().resolve()
    if not (root / "bounding_box_train").is_dir():
        nested = root / "Market-1501-v15.09.15"
        if (nested / "bounding_box_train").is_dir():
            return nested
        raise FileNotFoundError(
            f"Could not find bounding_box_train/ inside {root}."
        )
    return root


def parse_filename(filename: str) -> Optional[Tuple[int, int]]:
    """Return ``(pid, camid)`` for a Market-1501 filename, or ``None`` if unmatched."""
    match = PATTERN.match(filename)
    if not match:
        return None
    pid = int(match.group(1))
    camid = int(match.group(2))
    return pid, camid


def load_folder(folder: Path, keep_distractors: bool = False) -> Tuple[List[Sample], int, int]:
    """Parse all ``.jpg`` files in a Market-1501 folder.

    - Always drops junk images (``pid == -1``).
    - Keeps distractors (``pid == 0``) only when ``keep_distractors=True``
      (use ``True`` for ``bounding_box_test``).

    Returns ``(samples, num_dropped_junk, num_unmatched)``.
    """
    samples: List[Sample] = []
    dropped_junk = 0
    unmatched = 0

    for path in sorted(folder.glob("*.jpg")):
        parsed = parse_filename(path.name)
        if parsed is None:
            unmatched += 1
            continue
        pid, camid = parsed
        if pid == -1:
            dropped_junk += 1
            continue
        if pid == 0 and not keep_distractors:
            dropped_junk += 1
            continue
        samples.append(Sample(path=path, pid=pid, camid=camid))

    return samples, dropped_junk, unmatched


def unique_pids(samples: Iterable[Sample]) -> List[int]:
    """Return sorted unique positive identity IDs."""
    return sorted({s.pid for s in samples if s.pid > 0})


def make_id_splits(
    pids: Sequence[int],
    val_count: int = 150,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split identity IDs deterministically into ``(train_pids, val_pids)``."""
    ordered = sorted(set(pids))
    if val_count <= 0 or val_count >= len(ordered):
        raise ValueError(f"val_count ({val_count}) must be between 1 and {len(ordered) - 1}.")
    rng = random.Random(seed)
    rng.shuffle(ordered)
    val_pids = sorted(ordered[:val_count])
    train_pids = sorted(ordered[val_count:])
    return train_pids, val_pids


def save_id_list(path: Path, pids: Sequence[int]) -> None:
    """Write one zero-padded 4-digit identity ID per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{pid:04d}" for pid in sorted(pids)) + "\n", encoding="utf-8")


def load_id_list(path: Path) -> List[int]:
    """Read identity IDs written by ``save_id_list``."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [int(line) for line in lines]


def filter_by_pids(samples: Iterable[Sample], allowed_pids: Iterable[int]) -> List[Sample]:
    """Keep only samples whose ``pid`` is in ``allowed_pids``."""
    allowed = set(allowed_pids)
    return [s for s in samples if s.pid in allowed]


def main() -> None:
    """Verify train counts and write splits/train_ids.txt and splits/val_ids.txt."""
    root = get_dataset_dir()
    train_dir = root / "bounding_box_train"
    samples, dropped_junk, unmatched = load_folder(train_dir, keep_distractors=False)
    pids = unique_pids(samples)

    print(f"Dataset root: {root}")
    print(f"bounding_box_train: {len(samples)} images, {len(pids)} IDs "
          f"(dropped={dropped_junk}, unmatched={unmatched})")

    expected_images, expected_ids = 12936, 751
    if len(samples) != expected_images or len(pids) != expected_ids:
        print(f"WARNING: expected {expected_ids} IDs / {expected_images} images, "
              f"got {len(pids)} IDs / {len(samples)} images.")
    else:
        print("OK: train counts match official Market-1501 (751 IDs, 12,936 images).")

    train_pids, val_pids = make_id_splits(pids, val_count=150, seed=42)
    splits_dir = Path("splits")
    save_id_list(splits_dir / "train_ids.txt", train_pids)
    save_id_list(splits_dir / "val_ids.txt", val_pids)

    # Sanity checks: disjoint, complete
    assert not (set(train_pids) & set(val_pids)), "Train and val IDs overlap!"
    assert len(train_pids) + len(val_pids) == len(pids), "Split lost IDs!"
    train_imgs = len(filter_by_pids(samples, train_pids))
    val_imgs = len(filter_by_pids(samples, val_pids))
    print(f"Saved splits/train_ids.txt: {len(train_pids)} IDs ({train_imgs} images)")
    print(f"Saved splits/val_ids.txt:   {len(val_pids)} IDs ({val_imgs} images)")


if __name__ == "__main__":
    main()
