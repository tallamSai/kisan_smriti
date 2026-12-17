import numpy as np
import pandas as pd

from evaluation.ablations import csls, hub_scores, prf
from kisan_smriti.insight import route, topics


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_route_prefers_closest_labels():
    recs = pd.DataFrame({"QueryType": ["Pest"] * 3 + ["Scheme"] * 20, "Crop": ["Paddy"] * 23})
    scores = np.array([0.9, 0.88, 0.87] + [0.3] * 20)
    out = route(scores, recs, k=15)
    assert out["QueryType"][0] == "Pest"


def test_prf_and_csls_shapes():
    rng = np.random.default_rng(0)
    docs = _unit(rng.normal(size=(50, 8)))
    q = _unit(rng.normal(size=(3, 8)))
    assert prf(q, docs).shape == (3, 8)
    hubs = hub_scores(docs, k=5)
    assert csls(q @ docs.T, hubs).shape == (3, 50)


def test_topics_cover_all_records():
    rng = np.random.default_rng(1)
    docs = _unit(np.vstack([rng.normal(loc=c, size=(20, 4)) for c in (-3, 3)]))
    assign, medoids = topics(docs, n_topics=2, iters=5)
    assert len(assign) == 40 and set(assign) <= {0, 1}


def test_in_script_needs_same_crop_type_and_script():
    import numpy as np
    import pandas as pd

    from kisan_smriti.engine import Engine

    e = Engine.__new__(Engine)
    v = np.array([[1, 0], [0.99, 0.141], [0.99, 0.141], [0, 1]], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    recs = pd.DataFrame({"rid": ["a", "b", "c", "d"], "ans_script": ["Latn", "Guru", "Guru", "Guru"],
                         "Crop": ["Wheat", "Paddy", "Wheat", "Wheat"],
                         "QueryType": ["PP", "PP", "PP", "PP"]})
    e.index = type("I", (), {"records": recs, "vectors": v})()
    row, score = e.in_script("a", "Guru")
    assert row["rid"] == "c" and score > 0.9
    assert e.in_script("a", "Taml") is None
