"""Check an ordering rule on calibration data only: the first 30% of real questions and the
dev split of held-out answers. Writes evaluation/results/ordering_calibration.json.
The crop check (prefer_route_crop) was accepted from these numbers before the test sets
were looked at; script-first has no native-script dev set, so it was judged on test (see
experiments.md, row 24). Stored vectors only; no model call.
"""

import json
import os
import sys
from pathlib import Path

os.environ["OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kisan_smriti.engine import Engine  # noqa: E402

e = Engine()
qq = pd.read_parquet(ROOT / "data/index/eval_questions.parquet")
qd = qq.iloc[: int(0.3 * len(qq))]
sq = pd.read_parquet(ROOT / "data/index/eval_queries.parquet")
sd = sq[sq["split"] != "test"]
sets = {"real_calibration": list(zip(qd.QueryText, qd.Crop, qd.QueryType)),
        "answers_dev": list(zip(sd.KccAns, sd.Crop, sd.QueryType))}
out = {}
for name, rows in sets.items():
    for label, opt in (("without_crop_check", {"prefer_route_crop": False}), ("with_crop_check", {})):
        first, top3 = [], []
        for q, c, y in rows:
            h = e.ask(q, 5, **opt).result.hits
            m = [(x.row["QueryType"] == y) and (not c or x.row["Crop"] == c) for x in h] + [False] * 5
            first.append(m[0])
            top3.append(any(m[:3]))
        out.setdefault(name, {"n": len(rows)})[label] = {"first_card": float(np.mean(first)),
                                                        "any_of_3": float(np.mean(top3))}
(ROOT / "evaluation/results/ordering_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
