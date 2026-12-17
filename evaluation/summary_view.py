"""Experiment: score = (1 - a) * full-record similarity + a * call-summary similarity.

Both views are Param 2 Embedding vectors of the same record (document side). The weight a
is chosen on calibration data only (real-question calibration part + Indian-script dev
split), then reported once on the test sets. Stored vectors only; no model call.
"""

import os

os.environ["OFFLINE"] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.run import metrics, relevance, ci
from kisan_smriti import embed
from kisan_smriti.store import load_vectors

IDX = Path("data/index")
recs = pd.read_parquet(IDX / "records.parquet")
D = load_vectors(IDX).astype(np.float32)
S = load_vectors(IDX / "summary").astype(np.float32)
assert S.shape == D.shape, (S.shape, D.shape)
qq = pd.read_parquet(IDX / "eval_questions.parquet")
n_cal = int(0.3 * len(qq))
qv = embed.embed_texts(qq["QueryText"].tolist(), "query")
eq = pd.read_parquet(IDX / "eval_queries.parquet")
ev = embed.embed_texts(eq["KccAns"].tolist(), "query")
nq = pd.read_csv(Path(__file__).with_name("native_questions.csv"), keep_default_na=False)
nv = embed.embed_texts(nq["query"].tolist(), "query")


def nrel(df):
    m = recs["QueryType"].to_numpy()[None, :] == df["query_type"].to_numpy()[:, None]
    c = (recs["Crop"].to_numpy()[None, :] == df["crop"].to_numpy()[:, None]) | (df["crop"].to_numpy()[:, None] == "")
    return m & c


sets = {
    "real_cal": (qv[:n_cal], relevance(recs, qq.iloc[:n_cal])),
    "indic_dev": (ev[(eq["split"] == "dev").to_numpy()], relevance(recs, eq[eq["split"] == "dev"])),
    "real_test": (qv[n_cal:], relevance(recs, qq.iloc[n_cal:])),
    "indic_test": (ev[(eq["split"] == "test").to_numpy()], relevance(recs, eq[eq["split"] == "test"])),
    "native": (nv, nrel(nq)),
}
out = {}
for a in (0.0, 0.25, 0.5, 0.75, 1.0):
    row = {}
    for name, (q, rel) in sets.items():
        m = metrics((1 - a) * (q @ D.T) + a * (q @ S.T), rel)
        row[name] = {k: float(m[k].mean()) for k in ("label_match@5", "hit@5", "top1")}
    out[a] = row
    print(a, {n: (round(v["label_match@5"], 3), round(v["hit@5"], 3)) for n, v in row.items()}, flush=True)
# choose a on calibration data only: mean of label_match@5 and hit@5 over real_cal and indic_dev
score = {a: np.mean([out[a][n][k] for n in ("real_cal", "indic_dev") for k in ("label_match@5", "hit@5")]) for a in out}
best = max(score, key=score.get)
print("chosen on calibration:", best)
paired = {}
for name in ("real_test", "indic_test", "native"):
    q, rel = sets[name]
    m0 = metrics(q @ D.T, rel)
    m1 = metrics((1 - best) * (q @ D.T) + best * (q @ S.T), rel)
    paired[name] = {k: ci(m1[k] - m0[k]) for k in ("label_match@5", "hit@5", "top1")}
    print(name, {k: [round(x, 3) for x in v] for k, v in paired[name].items()})
Path("evaluation/results/summary_view.json").write_text(json.dumps({"grid": out, "chosen": best, "paired_vs_plain": paired}, indent=1))
