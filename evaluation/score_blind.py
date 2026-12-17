"""Score the blind grades: join evaluation/blind/to_grade.csv (graded) with the key.

Grades: 0 = does not help with the question, 1 = related but not the same problem,
2 = answers the same problem. Reports, per system, the mean grade of its top 3 and the
share of questions with at least one grade-2 result, with paired bootstrap intervals.
"""

import numpy as np
import pandas as pd

g = pd.read_csv("evaluation/blind/to_grade.csv", encoding="utf-8-sig")
k = pd.read_csv("evaluation/blind/key_do_not_open_before_grading.csv")
d = g.merge(k, on="item")
d = d[d["grade_0_1_2"].astype(str).str.strip().isin(["0", "1", "2"])]
d["grade"] = d["grade_0_1_2"].astype(int)
d["q"] = d["item"].str.split("-").str[0]
rows = []
for q, grp in d.groupby("q"):
    r = {"q": q}
    for s in ("param2", "tfidf"):
        mine = grp[grp["systems"].str.contains(s)]
        r[f"{s}_mean"] = mine["grade"].mean() if len(mine) else np.nan
        r[f"{s}_any2"] = float((mine["grade"] == 2).any()) if len(mine) else np.nan
    rows.append(r)
t = pd.DataFrame(rows).dropna()
rng = np.random.default_rng(0)


def ci(x):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


print(f"questions graded: {len(t)}")
for m in ("mean", "any2"):
    for s in ("param2", "tfidf"):
        v = ci(t[f"{s}_{m}"].to_numpy())
        print(f"{s:7s} {m}: {v[0]:.3f} [{v[1]:.3f}-{v[2]:.3f}]")
    dv = ci((t[f"param2_{m}"] - t[f"tfidf_{m}"]).to_numpy())
    print(f"param2 - tfidf {m}: {dv[0]:+.3f} [{dv[1]:+.3f} to {dv[2]:+.3f}]")
