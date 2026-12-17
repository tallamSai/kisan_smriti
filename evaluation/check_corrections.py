"""Correction questions ("not X, it is Y"): does the first card name the corrected problem?
Needs Param 2 for new questions (PARAM_BACKEND=local or the API). Prints each first card;
grading is by a person reading them (the expected problem is in corrections.csv), because
records spell pests many ways ("white fly", "pila ratua", "yellow powder on leaves").
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from kisan_smriti.engine import Engine  # noqa: E402

e = Engine()
for q, want in pd.read_csv(Path(__file__).with_name("corrections.csv")).itertuples(index=False):
    h = e.ask(q, 3).result.hits
    print(f"{q} | expected: {want} | first card: {h[0].row['QueryText'] if h else 'no reliable answer'}")
