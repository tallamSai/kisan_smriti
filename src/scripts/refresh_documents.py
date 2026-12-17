"""Apply answer-text rules that change what is embedded, then re-embed only changed records.

Rules: strip the Tamil "question: ... answer:" prefix from answers (keep the answer), and
drop answers that are mostly a referral to a masked phone number. Unchanged records hit the
vector cache, so only changed documents are sent to Param 2 Embedding (documents, no
instruction). Evaluation answers get the same rules (they are embedded as queries).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti import embed
from kisan_smriti.data import doc_text, is_contact_heavy, strip_qa_prefix
from kisan_smriti.store import save_vectors

IDX = Path("data/index")
recs = pd.read_parquet(IDX / "records.parquet")
before = len(recs)
recs["KccAns"] = recs["KccAns"].map(strip_qa_prefix)
recs = recs[~recs["KccAns"].map(is_contact_heavy) & (recs["KccAns"].str.len() >= 25)].reset_index(drop=True)
recs["doc"] = recs.apply(doc_text, axis=1)
vecs = embed.embed_texts(recs["doc"].tolist(), "document", batch_size=32, progress=True)
save_vectors(IDX, vecs)
recs.to_parquet(IDX / "records.parquet")
print(f"records {before} -> {len(recs)}")

q = pd.read_parquet(IDX / "eval_queries.parquet")
q["KccAns"] = q["KccAns"].map(strip_qa_prefix)
q = q[~q["KccAns"].map(is_contact_heavy) & (q["KccAns"].str.len() >= 25)].reset_index(drop=True)
embed.embed_texts(q["KccAns"].tolist(), "query", batch_size=32)
q.to_parquet(IDX / "eval_queries.parquet")
print("eval queries", len(q), np.isfinite(vecs).all())
