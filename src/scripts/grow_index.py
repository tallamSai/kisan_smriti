"""Grow the index in priority order: the thinnest scripts first.

Keeps the evaluation sets held out (their record ids and exact question texts are excluded),
writes the target plan to data/cache/grow_plan.parquet, then embeds documents in chunks.
Every vector is cached, so src/scripts/snapshot_grown.py can save an index at any point.
"""

import pandas as pd

from build_index import plan
from kisan_smriti import embed
from kisan_smriti.data import doc_text, is_useful_answer

PRIORITY = ["Telu", "Guru", "Beng", "Gujr", "Knda", "Orya", "Taml", "Deva", "Latn"]
CAP = {"Deva": 20000, "Latn": 20000}

evalq, _ = plan(3000, 2000, 100)
clean = pd.read_parquet("data/cache/clean.parquet")
qq = pd.read_parquet("data/index/eval_questions.parquet")
held = set(evalq["rid"]) | set(qq["rid"])
qtexts = set(qq["QueryText"].str.strip().str.lower())
pool = clean[~clean["rid"].isin(held) & ~clean["QueryText"].str.strip().str.lower().isin(qtexts)]
pool = pool[pool["KccAns"].map(is_useful_answer)]
# Keep every record already in the current index, then add more in priority order.
current = pd.read_parquet("data/index/records.parquet")["rid"]
parts = [pool[pool["rid"].isin(current)]]
for s in PRIORITY:
    g = pool[(pool["ans_script"] == s) & ~pool["rid"].isin(current)]
    parts.append(g.sample(min(CAP.get(s, len(g)), len(g)), random_state=17))
target = pd.concat(parts).drop_duplicates("rid").reset_index(drop=True)
target["doc"] = target.apply(doc_text, axis=1)
target.to_parquet("data/cache/grow_plan.parquet")
print("target", len(target), target["ans_script"].value_counts().to_dict(), flush=True)
for i in range(0, len(target), 512):
    embed.embed_texts(target["doc"].iloc[i : i + 512].tolist(), "document", batch_size=32)
    print(f"done {min(i + 512, len(target))}/{len(target)}", flush=True)
