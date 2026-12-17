"""Training-free extras computed from stored Param 2 vectors. No model runs here.

- route(): predict a question's crop and query type by a similarity-weighted vote of its
  nearest past records (a nearest-neighbour vote; no trained classifier), so a call can be routed to
  the right specialist even before an answer is chosen.
- label_boost(): measured in the evaluation only; it is off in the product.
- topics(): spherical k-means over the archive; each topic is named by its most central
  real record (the medoid), never by generated text.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def route(scores: np.ndarray, records: pd.DataFrame, k: int = 15,
          fields: tuple[str, ...] = ("QueryType", "Crop")) -> dict[str, tuple[str, float]]:
    """Weighted vote of the k nearest records. Returns {field: (label, share of vote)}."""
    top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
    top = top[np.isfinite(scores[top])]
    w = np.clip(scores[top], 0, None) ** 4  # sharpen: the closest records count most
    out = {}
    for f in fields:
        votes: dict[str, float] = defaultdict(float)
        for label, weight in zip(records[f].to_numpy()[top], w):
            if label:
                votes[label] += weight
        if votes:
            label, v = max(votes.items(), key=lambda kv: kv[1])
            out[f] = (label, v / max(sum(votes.values()), 1e-12))
    return out


def topics(docs: np.ndarray, n_topics: int = 40, iters: int = 25, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means. Returns (assignment per record, medoid record index per topic)."""
    rng = np.random.default_rng(seed)
    centres = docs[rng.choice(len(docs), n_topics, replace=False)]
    for _ in range(iters):
        assign = (docs @ centres.T).argmax(axis=1)
        for t in range(n_topics):
            members = docs[assign == t]
            if len(members):
                centres[t] = _normalise(members.mean(axis=0))
    assign = (docs @ centres.T).argmax(axis=1)
    medoids = np.array([
        int(np.flatnonzero(assign == t)[(docs[assign == t] @ centres[t]).argmax()]) if (assign == t).any() else -1
        for t in range(n_topics)
    ])
    return assign, medoids


def label_boost(scores: np.ndarray, labels: np.ndarray, k: int = 15, lam: float = 0.05) -> np.ndarray:
    """Add lam to records whose label matches the weighted vote of the query's k nearest records.

    The vote uses only labels already stored with the archive records (set by KCC staff).
    """
    out = scores.copy()
    for i in range(scores.shape[0]):
        top = np.argpartition(-scores[i], k)[:k]
        w = np.clip(scores[i, top], 0, None) ** 4
        votes: dict[str, float] = defaultdict(float)
        for lab, wt in zip(labels[top], w):
            votes[lab] += wt
        best = max(votes.items(), key=lambda kv: kv[1])[0]
        out[i] += lam * (labels == best)
    return out
