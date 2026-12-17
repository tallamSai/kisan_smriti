"""Load the saved index and answer queries. Shared by the app and the evaluation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti import embed
from kisan_smriti.crops import named_crop
from kisan_smriti.data import drop_excluded, script_of, usable_mask
from kisan_smriti.insight import route
from kisan_smriti.rank import Hit, Index, SearchResult, answer_groups, script_means, search
from kisan_smriti.safety import pesticides_to_check, status
from kisan_smriti.store import load_vectors

INDEX_DIR = Path("data/index")
SETTINGS = INDEX_DIR / "settings.json"  # thresholds measured on the dev split
MIN_ROUTE_VOTES = 3  # below this many close past calls, no route is suggested


@dataclass
class ProblemOption:
    label: str
    record_ids: list[str]


@dataclass
class Answer:
    result: SearchResult
    query_script: str
    latency_ms: float
    model_calls: int
    from_cache: bool
    routing: dict
    options: list[ProblemOption] = field(default_factory=list)
    ordered_hits: list[Hit] = field(default_factory=list)

    def hits_for_option(self, option: int, k: int = 5) -> list[Hit]:
        ids = set(self.options[option].record_ids)
        return sorted(self.ordered_hits, key=lambda hit: hit.row["rid"] not in ids)[:k]


def problem_options(hits: list[Hit], vectors: np.ndarray, threshold: float,
                    margin: float) -> list[ProblemOption]:
    """Group the nearest hits without chaining across dissimilar neighbours."""
    if len(hits) < 6:
        return []
    sims = vectors @ vectors.T
    groups: list[list[int]] = []
    for i in range(len(hits)):
        for group in groups:
            if np.all(sims[i, group] >= threshold):
                group.append(i)
                break
        else:
            groups.append([i])
    groups = [group for group in groups if len(group) >= 3]
    groups.sort(key=lambda group: -max(hits[i].score for i in group))
    if not 2 <= len(groups) <= 3:
        return []
    best, second = (max(hits[i].score for i in group) for group in groups[:2])
    if best - second > margin:
        return []
    options = []
    for group in groups:
        central = group[int(sims[np.ix_(group, group)].sum(axis=1).argmax())]
        lines = hits[central].row["QueryText"].splitlines()
        label = lines[0].strip() if lines else ""
        if len(label) > 100:
            label = label[:101].rsplit(maxsplit=1)[0]
            if len(label) > 100:
                label = hits[central].row["QueryText"].split()[0]
            label += "…"
        if not label or any(option.label == label for option in options):
            return []
        options.append(ProblemOption(label, [hits[i].row["rid"] for i in group]))
    return options


class Engine:
    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        vecs = load_vectors(index_dir).astype(np.float32)
        vecs /= np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        recs = pd.read_parquet(index_dir / "records.parquet")
        # Refuse a corrupt or mismatched index instead of returning wrong neighbours.
        if vecs.ndim != 2 or vecs.shape[0] != len(recs):
            raise ValueError(f"index mismatch: {vecs.shape} vectors for {len(recs)} records")
        if not np.isfinite(vecs).all() or (np.linalg.norm(vecs, axis=1) < 1e-6).any():
            raise ValueError("index has non-finite or zero vectors")
        self.meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        # Records with personal data, garbled text or only a hidden contact are never shown.
        vecs[~usable_mask(recs["KccAns"])] = 0.0
        self.index = Index(vecs, recs, script_means(vecs, recs["ans_script"].tolist()),
                           answer_groups(recs["KccAns"]))
        self.record_positions = {rid: i for i, rid in enumerate(recs["rid"])}
        self.settings = {"dup_threshold": 0.95, "abstain_below": None, "centre": False}
        settings = index_dir / SETTINGS.name
        if settings.exists():
            self.settings.update(json.loads(settings.read_text(encoding="utf-8")))
        aliases = index_dir / "crop_aliases.json"
        self.crop_aliases = (json.loads(aliases.read_text(encoding="utf-8"))
                             if self.settings.get("use_crop_aliases") and aliases.exists() else {})

    def ask(self, text: str, k: int = 5, *, filters: dict | None = None,
            centre: bool | None = None, prefer_script: bool = True,
            demote_banned: bool = True, prefer_route_crop: bool = True,
            use_crop_aliases: bool = True) -> Answer:
        """Closest past answers for `text`, as the app shows them.

        Indian-script queries can prioritise the same script among the 15 closest records.
        Banned pesticide mentions can be demoted. An explicit crop takes ordering priority.
        """
        a = self._ask(text, max(k, 15), filters=filters, centre=centre)
        opts = self.settings.get("problem_options")
        hits = a.result.hits
        if opts:
            a.options = self.options_for(hits[:15], **opts)
        a.ordered_hits = order_hits(hits, a.query_script, a.routing,
                                   prefer_script=prefer_script, demote_banned=demote_banned,
                                   prefer_route_crop=prefer_route_crop,
                                   crop=named_crop(drop_excluded(text), self.crop_aliases)
                                   if prefer_route_crop and use_crop_aliases else None)
        a.result.hits = a.ordered_hits[:k]
        return a

    def options_for(self, hits: list[Hit], threshold: float, margin: float) -> list[ProblemOption]:
        vectors = self.index.vectors[[self.record_positions[h.row["rid"]] for h in hits]]
        return problem_options(hits, vectors, threshold, margin)

    def _allowed(self, filters: dict | None) -> np.ndarray | None:
        if not filters:
            return None
        recs = self.index.records
        mask = np.ones(len(recs), dtype=bool)
        for col, val in filters.items():
            if val:
                mask &= (recs[col] == val).to_numpy()
        return mask

    def _ask(self, text: str, k: int = 5, *, filters: dict | None = None,
             centre: bool | None = None) -> Answer:
        t = time.time()
        before = embed.calls_made
        # A problem the farmer explicitly rules out ("not X, it is Y") is cut before embedding.
        q = embed.embed_texts([drop_excluded(text)], "query")[0]
        allowed = self._allowed(filters)
        qs = script_of(text)
        res = search(
            self.index, q, qs, k,
            centre=self.settings["centre"] if centre is None else centre,
            dup_threshold=self.settings["dup_threshold"],
            abstain_below=self.settings["abstain_below"],
            allowed=allowed,
            min_support=int(self.settings.get("min_support", 0)),
        )
        cut = self.settings["abstain_below"]
        if cut is not None and not res.abstained:
            # Every card shown must clear the same cut-off, not only the first one.
            res.hits = [h for h in res.hits if h.score >= cut]
        routing = {}
        if not res.abstained:
            # Vote only among records the search was allowed to use (same filters) AND that
            # clear the same cut-off as the cards: weak neighbours must not outvote close ones.
            scores = self.index.vectors @ q
            if allowed is not None:
                scores = np.where(allowed, scores, -np.inf)
            if cut is not None:
                scores = np.where(scores >= cut, scores, -np.inf)
            k_route = int(min(15, np.isfinite(scores).sum()))
            if k_route >= MIN_ROUTE_VOTES:
                routing = route(scores, self.index.records, k=k_route)
                routing["_votes"] = k_route
        calls = embed.calls_made - before
        return Answer(res, qs, (time.time() - t) * 1000, calls, calls == 0, routing)

    def more_like_this(self, rid: str, k: int = 5) -> SearchResult:
        """Neighbours of a stored record: uses stored vectors only, no model call."""
        recs = self.index.records
        i = int(np.flatnonzero(recs["rid"].to_numpy() == rid)[0])
        allowed = np.ones(len(recs), dtype=bool)
        allowed[i] = False
        res = search(self.index, self.index.vectors[i], recs.iloc[i]["ans_script"], k,
                     dup_threshold=self.settings["dup_threshold"], allowed=allowed)
        cut = self.settings["abstain_below"]
        if cut is not None:
            res.hits = [h for h in res.hits if h.score >= cut]
        return res

    def in_script(self, rid: str, script: str, min_score: float = 0.90):
        """The stored record closest to `rid` whose answer is written in `script`.

        Helps a reader who cannot read the matched answer's script: shows the nearest
        record they can read, with its similarity, instead of translating anything.
        Stored vectors only, no model call. Returns (row, score) or None.
        """
        recs = self.index.records
        i = int(np.flatnonzero(recs["rid"].to_numpy() == rid)[0])
        # Same script, same crop and same query type as KCC staff labelled them: a looser
        # rule surfaced related-but-different problems (e.g. powdery mildew for yellow rust).
        mask = ((recs["ans_script"] == script) & (recs["Crop"] == recs.iloc[i]["Crop"])
                & (recs["QueryType"] == recs.iloc[i]["QueryType"])).to_numpy().copy()
        mask[i] = False
        if not mask.any():
            return None
        sims = np.where(mask, self.index.vectors @ self.index.vectors[i], -np.inf)
        j = int(np.argmax(sims))
        return (recs.iloc[j], float(sims[j])) if sims[j] >= min_score else None


def order_hits(hits: list[Hit], script: str, routing: dict, *, prefer_script: bool = True,
               demote_banned: bool = True, prefer_route_crop: bool = True,
               crop: str | None = None) -> list[Hit]:
    if prefer_script and script != "Latn":
        hits = sorted(hits, key=lambda h: h.row["ans_script"] != script)
    rc = routing.get("Crop", ("", 0))[0] if prefer_route_crop else ""
    if rc and hits and hits[0].row["Crop"] != rc:
        # Move the closest answer about the voted crop to the top.
        j = next((i for i, h in enumerate(hits) if h.row["Crop"] == rc), None)
        if j is not None:
            hits = [hits[j]] + hits[:j] + hits[j + 1:]
    if demote_banned:
        hits = sorted(hits, key=lambda h: any(status(n) == "banned" for n in pesticides_to_check(h.row["KccAns"])))
    if crop:
        hits = sorted(hits, key=lambda h: h.row["Crop"] != crop)
    return hits
