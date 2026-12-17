"""Held-out *questions* for evaluation: the call summaries (QueryText) of KCC records
that are not in the index, embedded as queries. Their labels come from KCC staff."""

import pandas as pd

from build_index import SEED, plan
from kisan_smriti import embed

evalq, idx = plan(3000, 2000, 100)
clean = pd.read_parquet("data/cache/clean.parquet")
used = set(idx["rid"]) | set(evalq["rid"])
pool = clean[~clean["rid"].isin(used) & (clean["QueryText"].str.len() >= 20)]
qs = pool.sample(300, random_state=SEED + 1)[["rid", "QueryText", "Crop", "QueryType", "StateName"]]
embed.embed_texts(qs["QueryText"].tolist(), "query", progress=True)
qs.reset_index(drop=True).to_parquet("data/index/eval_questions.parquet")
print(len(qs), "questions")
