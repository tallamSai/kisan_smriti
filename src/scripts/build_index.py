"""Build the search index: sample cleaned KCC records, embed them with Param 2, save to disk.

Usage: python src/scripts/build_index.py --n-latin 16000 --n-native 8000
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from kisan_smriti import embed
from kisan_smriti.data import doc_text, load_clean
from kisan_smriti.store import load_vectors, save_vectors

OUT = Path("data/index")
SEED = 17


def plan(n_latin: int, n_native: int, eval_per_script: int):
    """Deterministic sample: the same arguments always give the same rows."""
    clean = Path("data/cache/clean.parquet")
    df = pd.read_parquet(clean) if clean.exists() else load_clean()
    if not clean.exists():
        df.to_parquet(clean)
    rng = np.random.default_rng(SEED)
    native = df[df["ans_script"] != "Latn"]
    eval_parts = [g.sample(min(eval_per_script, len(g)), random_state=SEED)
                  for _, g in native.groupby("ans_script") if len(g) >= 30]
    evalq = pd.concat(eval_parts)
    evalq["split"] = np.where(rng.random(len(evalq)) < 0.3, "dev", "test")
    rest = df.drop(evalq.index)
    latin = rest[rest["ans_script"] == "Latn"].sample(n_latin, random_state=SEED)
    nat = rest[rest["ans_script"] != "Latn"]
    nat = nat.sample(min(n_native, len(nat)), random_state=SEED)
    idx = pd.concat([latin, nat]).reset_index(drop=True)
    idx["doc"] = idx.apply(doc_text, axis=1)
    return evalq, idx


def save(idx: pd.DataFrame, vecs: np.ndarray, evalq: pd.DataFrame, took: float) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    save_vectors(OUT, vecs)
    idx.reset_index(drop=True).to_parquet(OUT / "records.parquet")
    evalq.reset_index(drop=True).to_parquet(OUT / "eval_queries.parquet")
    meta = {
        "model": embed.MODEL, "dim": int(vecs.shape[1]), "rows": len(idx),
        "eval_queries": len(evalq), "seed": SEED, "seconds": round(took, 1),
        "model_calls": embed.calls_made, "built_at": datetime.now(timezone.utc).isoformat(),
        "scripts": idx["ans_script"].value_counts().to_dict(),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-latin", type=int, default=16000)
    ap.add_argument("--n-native", type=int, default=8000)
    ap.add_argument("--eval-per-script", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    evalq, idx = plan(a.n_latin, a.n_native, a.eval_per_script)

    # Evaluation queries first (small), then documents; every vector is cached on disk,
    # so an interrupted build resumes where it stopped.
    t = time.time()
    embed.embed_texts(evalq["KccAns"].tolist(), "query", batch_size=a.batch, progress=True)
    vecs = embed.embed_texts(idx["doc"].tolist(), "document", batch_size=a.batch, progress=True)
    print(json.dumps(save(idx, vecs, evalq, time.time() - t), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
