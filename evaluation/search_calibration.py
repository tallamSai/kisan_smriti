"""Choose search settings on the real-question and answer-query dev splits only."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

os.environ["OFFLINE"] = "1"

import numpy as np
import pandas as pd

from kisan_smriti.crops import aliases_from_counts, named_crop, word_counts
from kisan_smriti.data import drop_excluded
from kisan_smriti.engine import Engine, order_hits

INDEX = Path("data/index")
RESULTS = Path("evaluation/results")


def matches(hit, crop, query_type):
    return (not crop or hit.row["Crop"] == crop) and hit.row["QueryType"] == query_type


def measure(hits, crop, query_type, options=()):
    matching = [matches(h, crop, query_type) for h in hits[:5]]
    ids = {h.row["rid"] for h in hits if matches(h, crop, query_type)}
    return [bool(matching and matching[0]), any(matching[:3]), any(matching), sum(matching) / 5,
            bool(options), any(ids.intersection(o.record_ids) for o in options)]


def metrics(values):
    names = ["first_card", "any_of_3", "hit@5", "label_match@5", "options_shown", "right_after_one_click"]
    rates = dict(zip(names, np.asarray(values, dtype=float).mean(axis=0).tolist()))
    rates["right_when_options_shown"] = (rates["right_after_one_click"] / rates["options_shown"]
                                        if rates["options_shown"] else None)
    return {"n": len(values), **rates}


def breakdown(rows, values):
    cohorts = defaultdict(list)
    scripts = defaultdict(list)
    for (cohort, script, *_), value in zip(rows, values):
        cohorts[cohort].append(value)
        scripts[script].append(value)
    return {"overall": metrics(values),
            "cohorts": {name: metrics(v) for name, v in cohorts.items()},
            "scripts": {name: metrics(v) for name, v in scripts.items()}}


def development_rows():
    real = pd.read_parquet(INDEX / "eval_questions.parquet")
    real = real.iloc[:int(len(real) * 0.3)]
    answers = pd.read_parquet(INDEX / "eval_queries.parquet")
    answers = answers[answers["split"] == "dev"]
    return [("real_calibration", "Latn", t, c, y) for t, c, y in
            real[["QueryText", "Crop", "QueryType"]].fillna("").itertuples(index=False, name=None)] + [
            ("answers_dev", s, t, c, y) for s, t, c, y in
            answers[["ans_script", "KccAns", "Crop", "QueryType"]].fillna("").itertuples(index=False, name=None)]


def main():
    engine = Engine(INDEX)
    rows = development_rows()
    records = engine.index.records
    counts = word_counts(records)
    crop_grid = [(n, r) for n in (12, 25, 50) for r in (0.90, 0.96, 0.99)]
    aliases = {params: aliases_from_counts(*counts, *params) for params in crop_grid}
    option_grid = [(t, m) for t in (0.74, 0.78, 0.82, 0.86, 0.90)
                   for m in (0.02, 0.04, 0.06)]
    crop_scores = defaultdict(list)
    prepared = []
    for _, _, text, crop, query_type in rows:
        query = drop_excluded(text)
        answer = engine._ask(text, 15)
        allowed = answer.result.hits
        base = order_hits(allowed, answer.query_script, answer.routing)
        crop_scores[None].append(measure(base, crop, query_type))
        prepared.append((query, answer))
        for params, dictionary in aliases.items():
            hits = order_hits(allowed, answer.query_script, answer.routing,
                              crop=named_crop(query, dictionary))
            crop_scores[params].append(measure(hits, crop, query_type))

    crop_results = {p: breakdown(rows, v) for p, v in crop_scores.items()}
    base = crop_results[None]["overall"]
    eligible = [p for p in crop_grid if all(crop_results[p]["overall"][m] >= base[m]
                                          for m in ("first_card", "hit@5", "label_match@5"))]
    chosen_crop = max(eligible, key=lambda p: tuple(crop_results[p]["overall"][m]
                     for m in ("first_card", "hit@5", "label_match@5"))) if eligible else None
    selected_aliases = aliases.get(chosen_crop, {})

    option_scores = defaultdict(list)
    for row, (query, answer) in zip(rows, prepared):
        _, _, _, crop, query_type = row
        named = named_crop(query, selected_aliases)
        allowed = answer.result.hits
        hits = order_hits(allowed, answer.query_script, answer.routing, crop=named)
        for params in option_grid:
            options = engine.options_for(allowed, *params)
            option_scores[params].append(measure(hits, crop, query_type, options))

    def option_utility(values):
        recovered = sum(not row[0] and row[5] for row in values)
        misses = sum(row[4] and not row[5] for row in values)
        return recovered - misses, recovered

    # Reward recovery of a wrong first card and penalise prompts with no matching group.
    chosen_options = max(option_grid, key=lambda p: option_utility(option_scores[p]))
    out = {
        "metric_notes": "Hit@5 counts queries with a matching label; label_match@5 counts matching slots.",
        "selected_crop": chosen_crop, "selected_options": chosen_options,
        "crop": {str(p): result for p, result in crop_results.items()},
        "options": {str(p): {**breakdown(rows, v), "utility": option_utility(v)}
                    for p, v in option_scores.items()},
    }
    (RESULTS / "search_calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in out.items() if key.startswith("selected")}))


if __name__ == "__main__":
    main()
