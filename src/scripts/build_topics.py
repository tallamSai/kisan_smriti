"""Group the indexed archive into topics from stored vectors (no model call).

Each topic is named by its most central real record and summarised by label counts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti.insight import topics
from kisan_smriti.store import load_vectors, save_vectors

IDX = Path("data/index")


def main(n_topics: int = 40) -> None:
    vecs = load_vectors(IDX).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    recs = pd.read_parquet(IDX / "records.parquet")
    assign, medoids = topics(vecs, n_topics)
    out = []
    for t, m in enumerate(medoids):
        members = recs[assign == t]
        if m < 0 or len(members) == 0:
            continue
        out.append({
            "topic": t, "size": int(len(members)), "medoid_rid": recs.iloc[m]["rid"],
            "name": recs.iloc[m]["QueryText"],
            "top_crops": members["Crop"].value_counts().head(3).to_dict(),
            "top_query_types": members["QueryType"].value_counts().head(3).to_dict(),
            "top_states": members["StateName"].value_counts().head(3).to_dict(),
            "scripts": members["ans_script"].value_counts().to_dict(),
        })
    pd.DataFrame({"rid": recs["rid"], "topic": assign}).to_parquet(IDX / "topics.parquet")
    (IDX / "topics.json").write_text(json.dumps(sorted(out, key=lambda x: -x["size"]), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} topics")


if __name__ == "__main__":
    main()
