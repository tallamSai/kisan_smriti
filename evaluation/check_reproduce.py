"""CI check: re-running the evaluation must reproduce the committed numbers.

Compares every number in evaluation/results/eval.json with a committed copy, allowing
0.005 (half a percentage point). The BM25 baseline gets 0.02: many records tie on its
word scores, and the order of tied records can differ between machines, which moves one
or two questions. Param 2 and TF-IDF numbers are held to 0.005.
Usage: python evaluation/check_reproduce.py committed.json evaluation/results/eval.json
"""

import json
import sys

TOL = 0.005
TOL_BM25 = 0.02


def walk(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            yield from walk(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}/{k}")
    elif isinstance(a, list):
        for i, x in enumerate(a):
            yield from walk(x, b[i] if isinstance(b, list) and i < len(b) else None, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        tol = TOL_BM25 if "BM25" in path else TOL
        if not isinstance(b, (int, float)) or abs(a - b) > tol:
            yield path, a, b


old, new = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
bad = list(walk(old, new))
for p, a, b in bad[:20]:
    print(f"differs: {p}: committed {a}, re-run {b}")
print(f"{len(bad)} numbers outside tolerance {TOL}")
sys.exit(1 if bad else 0)
