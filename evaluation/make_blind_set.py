"""Build a blind grading set: for sampled held-out questions, the top 3 results of Param 2
and of character n-gram TF-IDF, pooled, de-duplicated and shuffled, with the source hidden.

Writes evaluation/blind/to_grade.csv (what the grader sees) and
evaluation/blind/key_do_not_open_before_grading.csv (which system returned each item). Uses stored vectors; no model call.
"""

import os

os.environ["OFFLINE"] = "1"

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from kisan_smriti import embed
from kisan_smriti.store import load_vectors

IDX = Path("data/index")
rng = np.random.default_rng(2026)
recs = pd.read_parquet(IDX / "records.parquet")
vecs = load_vectors(IDX).astype(np.float32)
# 20 real questions from the locked test part (never the calibration part) and 3 native-script
# questions per language (24), so the cross-script claim is graded too.
real = pd.read_parquet(IDX / "eval_questions.parquet")
real = real.iloc[int(0.3 * len(real)):]
real = real[real["QueryText"].str.len() >= 25].sample(20, random_state=2026)
nat = pd.read_csv(Path(__file__).with_name("native_questions.csv"), keep_default_na=False)
nat = nat.groupby("lang", group_keys=False).apply(lambda g: g.sample(3, random_state=2026))
qq = pd.DataFrame({"QueryText": list(real["QueryText"]) + list(nat["query"])}).reset_index(drop=True)
qv = embed.embed_texts(qq["QueryText"].tolist(), "query")
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(recs["doc"])
D = tf.transform(recs["doc"])
T = (tf.transform(qq["QueryText"]) @ D.T).toarray()
P = qv @ vecs.T
# Grades: 2 = answers this exact problem, 1 = right crop and related, 0 = not useful.
rows, key = [], []
for i, q in qq.iterrows():
    items = {}
    for name, sc in (("param2", P[i]), ("tfidf", T[i])):
        for j in np.argsort(-sc)[:3]:
            items.setdefault(int(j), set()).add(name)
    order = list(items)
    rng.shuffle(order)
    for j in order:
        r = recs.iloc[j]
        item = f"q{i:02d}-{r['rid']}"
        rows.append({"item": item, "question": q["QueryText"], "result_summary": r["QueryText"],
                     "result_answer": r["KccAns"][:400], "crop": r["Crop"], "state": r["StateName"],
                     "grade_0_1_2": ""})
        key.append({"item": item, "systems": "+".join(sorted(items[j]))})
Path("evaluation/blind").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("evaluation/blind/to_grade.csv", index=False, encoding="utf-8-sig")
Path("evaluation/blind").mkdir(exist_ok=True)
pd.DataFrame(key).to_csv("evaluation/blind/key_do_not_open_before_grading.csv", index=False)
print(len(qq), "questions,", len(rows), "items to grade")
