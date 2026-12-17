"""Save an index from data/cache/grow_plan.parquet using only vectors already cached.

No model call (OFFLINE=1). Run src/scripts/apply_filters.py afterwards to apply the cleaning
rules and refresh meta.json, then evaluation.run, build_topics and export_query_cache.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ["OFFLINE"] = "1"

import numpy as np
import pandas as pd

from kisan_smriti import embed
from kisan_smriti.store import load_vectors, save_vectors

IDX = Path("data/index")
plan = pd.read_parquet("data/cache/grow_plan.parquet")
con = embed._db()
have = {k for (k,) in con.execute("SELECT k FROM v")}
con.close()
idx = plan[[embed._key(t, "document") in have for t in plan["doc"]]].reset_index(drop=True)
vecs = embed.embed_texts(idx["doc"].tolist(), "document")
save_vectors(IDX, vecs)
idx.to_parquet(IDX / "records.parquet")
meta = json.loads((IDX / "meta.json").read_text(encoding="utf-8"))
meta.update({"rows": len(idx), "rows_embedded": len(idx), "built_at": datetime.now(timezone.utc).isoformat(),
             "scripts": {k: int(v) for k, v in idx["ans_script"].value_counts().items()},
             "build": "src/scripts/grow_index.py + src/scripts/snapshot_grown.py"})
(IDX / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print("snapshot", len(idx), meta["scripts"])
