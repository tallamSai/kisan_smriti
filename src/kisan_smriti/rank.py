"""Search over stored Param 2 vectors. Pure arithmetic: no model runs here.

Steps for one query vector q against document vectors D (all L2-normalised):
1. score = D @ q (dot product = cosine, as the model card specifies)
2. optional: per-script centering, which removes each script's mean direction so that
   documents are not favoured just for sharing the query's script
3. merge near-duplicates among the top candidates, so each answer appears once,
   with ""N near-identical records grouped in this search"" = the size of its group
4. abstain when even the best score is below a threshold measured on held-out data
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Hit:
    row: dict
    score: float
    group_size: int
    group_rids: list[str] = field(default_factory=list)


@dataclass
class SearchResult:
    hits: list[Hit]
    abstained: bool
    top_score: float


@dataclass
class Index:
    vectors: np.ndarray            # (n, d) float32, L2-normalised
    records: pd.DataFrame          # one row per vector, same order
    script_means: dict[str, np.ndarray]
    groups: np.ndarray | None = None  # one id per distinct answer text (see answer_groups)
    _centred_docs: np.ndarray | None = None

    @property
    def centred_docs(self) -> np.ndarray:
        if self._centred_docs is None:
            self._centred_docs = self.centred(self.vectors, self.records["ans_script"].to_numpy())
        return self._centred_docs

    def centred(self, v: np.ndarray, scripts: np.ndarray | list[str]) -> np.ndarray:
        out = v.copy()
        for s in set(scripts):
            mask = np.asarray(scripts) == s
            mu = self.script_means.get(s, self.script_means["__all__"])
            out[mask] = out[mask] - mu
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)


def script_means(vectors: np.ndarray, scripts: list[str], min_count: int = 50) -> dict[str, np.ndarray]:
    means = {"__all__": vectors.mean(axis=0)}
    arr = np.asarray(scripts)
    for s in set(scripts):
        mask = arr == s
        if mask.sum() >= min_count:
            means[s] = vectors[mask].mean(axis=0)
    return means


def answer_groups(answers) -> np.ndarray:
    """One id per distinct answer text (lower case, letters and digits only). KCC often logs
    the same answer many times; the support check counts distinct answers, not copies."""
    import unicodedata
    # Keep letters, digits AND combining marks (Indian vowel signs: कल and काल differ).
    canon = ["".join(c for c in str(a).lower() if unicodedata.category(c)[0] in "LMN") for a in answers]
    return pd.factorize(pd.Series(canon))[0]


def support_counts(scores: np.ndarray, cut: float, groups: np.ndarray | None) -> np.ndarray:
    """Per row of `scores`: how many distinct answers score at or above `cut`."""
    m = np.atleast_2d(scores) >= cut
    if groups is None:
        return m.sum(axis=1)
    return np.array([len(np.unique(groups[row])) for row in m])


TEXT_DUP = 0.8  # share of the shorter answer's 5-character pieces found in the other


def _shingles(text: str) -> set[str]:
    t = " ".join(text.split())
    return {t[k:k + 5] for k in range(max(1, len(t) - 4))}


def _overlap(a: set[str], b: set[str]) -> float:
    """How much of the shorter answer appears in the other (1.0 = contained word for word).
    Catches KCC template answers copied with small edits, e.g. "मिली" vs "मिलीलीटर"."""
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def search(
    index: Index,
    q: np.ndarray,
    q_script: str,
    k: int = 5,
    *,
    centre: bool = False,
    dup_threshold: float = 0.95,
    abstain_below: float | None = None,
    allowed: np.ndarray | None = None,
    pool: int = 60,
    min_support: int = 0,
) -> SearchResult:
    docs = index.vectors
    if centre:
        q = index.centred(q[None, :], [q_script])[0]
        docs = index.centred_docs
    scores = docs @ q
    # Support check: a farming question the archive knows has many close past records; an
    # off-topic one that happens to resemble a single record has very few. Counted over the
    # whole archive (before filters), so a narrow state or crop filter does not trigger it.
    if abstain_below is not None and min_support > 1:
        support = int(support_counts(scores, abstain_below, index.groups)[0])
        if support < min_support:
            return SearchResult([], True, float(scores.max()))
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    top = np.argpartition(-scores, min(pool, len(scores) - 1))[:pool]
    top = top[np.argsort(-scores[top])]
    top = top[np.isfinite(scores[top])]
    if len(top) == 0:
        return SearchResult([], True, float("-inf"))
    top_score = float(scores[top[0]])
    if abstain_below is not None and top_score < abstain_below:
        return SearchResult([], True, top_score)

    # Greedy near-duplicate grouping on the raw Param 2 vectors.
    raw = index.vectors[top]
    if "KccAns" in index.records:
        answers = index.records["KccAns"].str.lower().to_numpy()[top]
    else:  # small test indexes carry no answer text
        answers = np.arange(len(top)).astype(str)
    sims = raw @ raw.T
    shingles = [_shingles(t) for t in answers]
    taken = np.zeros(len(top), dtype=bool)
    hits: list[Hit] = []
    for i in range(len(top)):
        if taken[i]:
            continue
        # Same answer text counts as a duplicate too: KCC often logs one answer under
        # differently worded summaries, which the vectors alone do not always merge.
        same_text = np.array([_overlap(shingles[i], sh) >= TEXT_DUP for sh in shingles])
        group = np.where(((sims[i] >= dup_threshold) | same_text) & ~taken)[0]
        taken[group] = True
        rec = index.records.iloc[top[i]].to_dict()
        hits.append(Hit(rec, float(scores[top[i]]), len(group),
                        [index.records.iloc[top[j]]["rid"] for j in group]))
        if len(hits) == k:
            break
    return SearchResult(hits, False, top_score)
