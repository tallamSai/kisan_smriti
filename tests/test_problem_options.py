import numpy as np

from kisan_smriti.crops import named_crop
from kisan_smriti.engine import Answer, order_hits, problem_options
from kisan_smriti.rank import Hit, SearchResult


def test_problem_options_reorder_existing_hits():
    hits = [Hit({"rid": str(i), "QueryText": f"Problem {i}", "Crop": "Wheat"},
                0.85 - i * 0.01, 1) for i in range(6)]
    vectors = np.repeat(np.eye(2), 3, axis=0)
    opts = problem_options(hits, vectors, 0.9, 0.04)
    assert [o.label for o in opts] == ["Problem 0", "Problem 3"]
    answer = Answer(SearchResult(hits[:5], False, 0.85), "Latn", 0, 0, True, {}, opts, hits)
    assert answer.hits_for_option(1, k=6) == hits[3:] + hits[:3]
    assert not problem_options(hits, vectors, 0.9, 0.02)


def test_crop_aliases_only_prioritise_unambiguous_crops():
    aliases = {"gehun": "Wheat", "మిరపలో": "Chillies"}
    wheat = Hit({"Crop": "Wheat", "KccAns": "Wheat advice"}, 0.8, 1)
    chilli = Hit({"Crop": "Chillies", "KccAns": "Chilli advice"}, 0.9, 1)
    baseline = [chilli, wheat]
    assert order_hits(baseline, "Latn", {}, crop=named_crop("gehun", aliases)) == [wheat, chilli]
    assert named_crop("మిరపలో తామర పురుగులు", aliases) == "Chillies"
    assert named_crop("gehun / మిరపలో", aliases) is None
    assert named_crop("unknown crop", aliases) is None


def test_native_crop_names_match_inflected_forms():
    from kisan_smriti.crops import aliases_from_counts
    from collections import Counter, defaultdict

    aliases = aliases_from_counts(defaultdict(Counter), defaultdict(Counter), 1, 0.9)
    assert named_crop("कांद्यावर करपा रोग आला आहे", aliases) == "Onion"  # Marathi "on the onion"
    assert named_crop("ଧାନରେ ବାଦାମୀ ଶୋଷକ ପୋକ", aliases) == "Paddy (Dhan)"  # Odia "in paddy"
    assert named_crop("ಅಡಿಕೆಯಲ್ಲಿ ಕೊಳೆ ರೋಗ", aliases) == "Arecanut"
    assert named_crop("আলুর নাবি ধসা রোগ", aliases) == "Potato"
    assert named_crop("meri bhains doodh kam de rahi hai", aliases) == "Bovine(Cow,Buffalo)"
    assert named_crop("पत्ते पीले हो रहे हैं", aliases) is None
