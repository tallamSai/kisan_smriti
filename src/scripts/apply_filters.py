"""Re-apply the cleaning rules to a saved index without any model call.

Drops records the current rules reject and masks contact details in the rest.
Vectors are kept for the surviving records, so nothing is re-embedded.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti.data import is_useful_answer, mask_contacts, strip_qa_prefix
from kisan_smriti.store import load_vectors, save_vectors

IDX = Path("data/index")
_LEAD = re.compile(r"^(?:farmer )?(?:asked|asking|ask|query|information|info)(?: (?:about|regarding|for|on|of|the|to|query|information))* ")


def canon(t: str) -> str:
    """Lowercase, letters and digits only, without the call-log lead-in ("asked about ...")."""
    t = re.sub(r"[\W_]+", " ", t.lower()).strip()
    return _LEAD.sub("", t)

recs = pd.read_parquet(IDX / "records.parquet")
vecs = load_vectors(IDX)
keep = recs["KccAns"].map(is_useful_answer).to_numpy()
recs = recs[keep].reset_index(drop=True)
for col in ("KccAns", "QueryText", "doc"):
    recs[col] = recs[col].map(mask_contacts)
save_vectors(IDX, vecs[keep])
recs.to_parquet(IDX / "records.parquet")
q = pd.read_parquet(IDX / "eval_queries.parquet")
# Drop evaluation answers that also appear word for word in the index (leakage).
indexed = set(recs["KccAns"].map(canon))
qk = q["KccAns"].map(is_useful_answer) & ~q["KccAns"].map(lambda a: canon(strip_qa_prefix(mask_contacts(a)))).isin(indexed)
q[qk].reset_index(drop=True).to_parquet(IDX / "eval_queries.parquet")
print(f"index: kept {keep.sum()} of {len(keep)}; eval queries: kept {qk.sum()} of {len(qk)}")

# Real-question test set: drop questions whose text appears word for word in the index
# (ignoring case, punctuation and the "asked about" lead-in), so a match cannot come from a copied summary.
qq_path = IDX / "eval_questions.parquet"
if qq_path.exists():
    qq = pd.read_parquet(qq_path)
    seen = set(recs["QueryText"].map(canon))
    garbled = qq["QueryText"].str.count(r"\?") >= 3
    keep_q = ~qq["QueryText"].map(canon).isin(seen) & ~garbled
    qq[keep_q].reset_index(drop=True).to_parquet(qq_path)
    print(f"real questions: kept {int(keep_q.sum())} of {len(qq)} (dropped garbled ones and copies of indexed summaries, ignoring case and punctuation)")

# Keep the index metadata in step with what is actually indexed.
import json  # noqa: E402

meta_path = IDX / "meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta["rows_embedded"] = meta.get("rows_embedded", meta.get("rows"))
meta["rows"] = int(len(recs))
meta["scripts"] = {k: int(v) for k, v in recs["ans_script"].value_counts().items()}
meta["eval_queries"] = int(qk.sum())
meta["cleaning"] = "src/scripts/apply_filters.py: personal-status, weather and contact rules; contacts masked"
meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print("meta.json updated:", meta["rows"], "rows")
