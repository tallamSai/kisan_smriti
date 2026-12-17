"""Read and write the index vectors as float16 parts small enough for GitHub (< 50 MB each)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PART_ROWS = 20000  # 20,000 x 1,024 float16 = 41 MB


def save_vectors(index_dir: Path, vecs: np.ndarray) -> None:
    for old in list(index_dir.glob("vectors_*.npy")) + [index_dir / "vectors.npy"]:
        old.unlink(missing_ok=True)
    v = vecs.astype(np.float16)
    for n, i in enumerate(range(0, len(v), PART_ROWS)):
        np.save(index_dir / f"vectors_{n:03d}.npy", v[i : i + PART_ROWS])


def load_vectors(index_dir: Path) -> np.ndarray:
    parts = sorted(index_dir.glob("vectors_*.npy"))
    if not parts:
        return np.load(index_dir / "vectors.npy")
    return np.concatenate([np.load(p) for p in parts])
