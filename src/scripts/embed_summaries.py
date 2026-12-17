"""Embed each record's call summary on its own (Param 2, document side, no instruction).

The summary names the exact problem ("pink bollworm in cotton"); the full record text is
dominated by the answer. A second view lets the search weigh the exact problem. Vectors are
cached; the output is data/index/summary_vectors_*.npy in record order.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti import embed
from kisan_smriti.data import summary_text

IDX = Path("data/index")
recs = pd.read_parquet(IDX / "records.parquet")
texts = recs.apply(summary_text, axis=1).tolist()
uniq = list(dict.fromkeys(texts))
print("unique summaries", len(uniq), flush=True)
for i in range(0, len(uniq), 1024):
    embed.embed_texts(uniq[i : i + 1024], "document", batch_size=32)
    print(f"done {min(i + 1024, len(uniq))}/{len(uniq)}", flush=True)
vecs = embed.embed_texts(texts, "document")
OUT = IDX / "summary"
OUT.mkdir(exist_ok=True)
from kisan_smriti.store import save_vectors  # noqa: E402

save_vectors(OUT, vecs)
print("saved", vecs.shape, np.isfinite(vecs).all())
