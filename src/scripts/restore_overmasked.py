"""Restore answers the old e-mail rule over-masked (doses such as "Multi K @ 5 g/l"), then
drop records the current personal-status and weather rules reject. No model call: run
refresh_documents.py afterwards to re-embed the changed texts.
"""

from pathlib import Path

import pandas as pd

from kisan_smriti.data import is_useful_answer, mask_contacts, norm, strip_qa_prefix

IDX = Path("data/index")
_OLD_EMAIL = __import__("re").compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_OLD_PHONE = __import__("kisan_smriti.data", fromlist=["_PHONE"])._PHONE


def old_mask(t: str) -> str:
    return _OLD_PHONE.sub("[phone hidden]", _OLD_EMAIL.sub("[email hidden]", t))


recs = pd.read_parquet(IDX / "records.parquet")
bad = recs["KccAns"].str.contains("[email hidden]", regex=False)
raw = pd.read_parquet("data/raw/kcc.parquet", columns=["QueryText", "KccAns"])
raw = raw[raw["QueryText"].fillna("").map(norm).isin(set(recs.loc[bad, "QueryText"]))].copy()
raw["qn"] = raw["QueryText"].fillna("").map(norm)
raw["an"] = raw["KccAns"].fillna("").map(norm)
fixed = 0
for i in recs.index[bad]:
    for a in raw.loc[raw["qn"] == recs.at[i, "QueryText"], "an"]:
        if strip_qa_prefix(old_mask(a)) == recs.at[i, "KccAns"]:
            recs.at[i, "KccAns"] = strip_qa_prefix(mask_contacts(a))
            fixed += 1
            break
keep = recs["KccAns"].map(is_useful_answer)
print(f"restored {fixed} of {int(bad.sum())}; dropped {int((~keep).sum())} by current rules")
recs[keep].reset_index(drop=True).to_parquet(IDX / "records.parquet")
