"""Ranking variants measured in the evaluation only. None of them runs in the product."""

from __future__ import annotations

import numpy as np


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def prf(q: np.ndarray, docs: np.ndarray, m: int = 3, beta: float = 0.5) -> np.ndarray:
    """Rocchio feedback for a batch of queries q (n, d) against docs (N, d)."""
    s = q @ docs.T
    top = np.argpartition(-s, m, axis=1)[:, :m]
    centroid = docs[top].mean(axis=1)
    return _normalise(q + beta * centroid)


def hub_scores(docs: np.ndarray, k: int = 10, block: int = 2048) -> np.ndarray:
    """Mean similarity of each record to its k nearest other records."""
    r = np.empty(len(docs), dtype=np.float32)
    for i in range(0, len(docs), block):
        s = docs[i : i + block] @ docs.T
        for j in range(s.shape[0]):
            s[j, i + j] = -1.0
        r[i : i + block] = np.sort(np.partition(s, -k, axis=1)[:, -k:], axis=1).mean(axis=1)
    return r


def csls(scores: np.ndarray, hubs: np.ndarray) -> np.ndarray:
    """CSLS ranking score for query-document scores; the query term is constant per query."""
    return 2 * scores - hubs[None, :] if scores.ndim == 2 else 2 * scores - hubs
