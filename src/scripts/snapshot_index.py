"""Save an index from the vectors already cached, without any model call.

Lets the app and evaluation run while a long build is still embedding.
Usage: python src/scripts/snapshot_index.py --n-latin 3000 --n-native 2000
"""

import argparse
import os

os.environ["OFFLINE"] = "1"

import numpy as np

from kisan_smriti import embed
from build_index import plan, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-latin", type=int, default=3000)
    ap.add_argument("--n-native", type=int, default=2000)
    ap.add_argument("--eval-per-script", type=int, default=100)
    a = ap.parse_args()
    evalq, idx = plan(a.n_latin, a.n_native, a.eval_per_script)
    con = embed._db()
    have = {k for (k,) in con.execute("SELECT k FROM v")}
    keep = [embed._key(t, "document") in have for t in idx["doc"]]
    idx = idx[keep]
    vecs = embed.embed_texts(idx["doc"].tolist(), "document")
    print(save(idx, vecs, evalq, 0.0))


if __name__ == "__main__":
    main()
