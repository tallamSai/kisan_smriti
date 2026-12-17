"""Copy the vectors of all example and evaluation questions into data/index/queries.sqlite."""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "app"))
from kisan_smriti import embed  # noqa: E402

texts = pd.read_parquet("data/index/eval_queries.parquet")["KccAns"].tolist()
texts += pd.read_parquet("data/index/eval_questions.parquet")["QueryText"].tolist()
texts += pd.read_csv("evaluation/extra_queries.csv", keep_default_na=False)["query"].tolist()
texts += pd.read_csv("evaluation/native_questions.csv", keep_default_na=False)["query"].tolist()
from presets import PRESETS  # noqa: E402

texts += [q for _, q, *_ in PRESETS]
embed.embed_texts(texts, "query")  # fills the main cache (API only for any missing)
src = embed._db()
dst = sqlite3.connect("data/index/queries.sqlite")
dst.execute("CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, vec BLOB)")
keys = [embed._key(t, "query") for t in texts]
rows = []
for i in range(0, len(keys), 500):
    chunk = keys[i : i + 500]
    rows += src.execute(f"SELECT k, vec FROM v WHERE k IN ({','.join('?' * len(chunk))})", chunk).fetchall()
with dst:
    dst.executemany("INSERT OR REPLACE INTO v VALUES (?, ?)", rows)
print(f"shipped {len(rows)} question vectors")
