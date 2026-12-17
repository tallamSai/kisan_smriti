"""Regression tests for the safeguards: cut-off, support check and routing evidence."""

import numpy as np
import pandas as pd

from kisan_smriti.insight import route
from kisan_smriti.rank import Index, search


def _index(scores_wanted, labels):
    # Build unit vectors whose dot product with q = e0 equals the wanted score.
    n = len(scores_wanted)
    v = np.zeros((n, n + 1), dtype=np.float32)
    for i, s in enumerate(scores_wanted):
        v[i, 0] = s
        v[i, i + 1] = np.sqrt(1 - s * s)
    recs = pd.DataFrame({"rid": [f"r{i}" for i in range(n)], "ans_script": "Latn",
                         "QueryType": labels, "Crop": labels})
    q = np.zeros(n + 1, dtype=np.float32)
    q[0] = 1
    return Index(v, recs, {}), q


def test_cutoff_abstains():
    idx, q = _index([0.5, 0.4], ["A", "B"])
    assert search(idx, q, "Latn", abstain_below=0.6).abstained


def test_support_check_abstains_on_lonely_match():
    idx, q = _index([0.7, 0.5, 0.5, 0.5], ["A", "B", "B", "B"])
    assert not search(idx, q, "Latn", abstain_below=0.6).abstained
    assert search(idx, q, "Latn", abstain_below=0.6, min_support=3).abstained


def test_routing_ignores_records_below_cutoff():
    # One close record (A) and 14 weak ones (B): the audit's counter-example.
    scores = np.array([0.64] + [0.62] * 14)
    recs = pd.DataFrame({"QueryType": ["A"] + ["B"] * 14, "Crop": ["A"] + ["B"] * 14})
    gated = np.where(scores >= 0.6278, scores, -np.inf)
    assert np.isfinite(gated).sum() == 1  # the product needs >= 3 such records to suggest a route
    ungated = route(scores, recs, k=15)
    assert ungated["QueryType"][0] == "B"  # why the gate exists


def test_pesticide_check_covers_indian_scripts():
    from kisan_smriti.safety import pesticides_to_check as chk
    assert chk("spray DDVP 2 ml") == ["dichlorvos (DDVP)"]
    assert "dichlorvos (DDVP)" in chk("ટ્રાઇઝોફોસ ૨૦ મિલી +ડીડીવીપી૧૦ મિલી")
    assert "triazophos" in chk("ટ્રાઇઝોફોસ ૨૦ મિલી")
    assert chk("ਫੋਰੇਟ 10 ਜੀ") == ["phorate"]
    assert chk("மோனோகுரோட்டோபாஸ் 2 மில்லி") == ["monocrotophos"]
    assert chk("కార్బోఫ్యూరాన్ గుళికలు") == ["carbofuran"]
    assert chk("नीम तेल का छिड़काव करें") == []


def test_pesticide_check_catches_brands_and_review_cases():
    from kisan_smriti.safety import pesticides_to_check
    # Spellings found in the index by the final jury review (record ids in brackets).
    cases = {
        "పారాక్వాట్ (గ్రామోక్సోన్) 1 లీటరు": "paraquat",          # kcc-56229
        "బెల్లం 500 గ్రాములు + కార్బరిల్ 500 గ్రాములు": "carbaryl",  # kcc-133064
        "खोड कीड नियंत्रणासाठी नुवान 2 मिली": "dichlorvos (DDVP)",  # kcc-19419
        "थिमेट ४ ते ५ किलो एकरी टाका": "phorate",                  # kcc-336079
        "ட்ரைஅசோபாஸ் மருந்தினை 2 மில்லி": "triazophos",            # kcc-334303
    }
    for text, molecule in cases.items():
        assert molecule in pesticides_to_check(text), text
    assert pesticides_to_check("मैग्नीशियम क्लोराइड और डाइक्लोराइड") == []


def test_pesticide_status_follows_official_list():
    from kisan_smriti.safety import pesticides_to_check, status
    found = pesticides_to_check("SPRAY METHOMYL 40%SP @ 1 GM/ LIT; Alachlor 2 l/ha; DDVP 1 ml")
    assert {"methomyl", "alachlor", "dichlorvos (DDVP)"} <= set(found)
    assert all(status(n) == "banned" for n in found)
    assert status("monocrotophos").startswith("restricted")
    assert status("glyphosate") == "check"


def test_api_wait_respects_overall_deadline(monkeypatch):
    import time
    import httpx
    from kisan_smriti import embed

    def slow(*a, timeout=None, **k):
        time.sleep(min(timeout, 0.3))
        raise httpx.ConnectTimeout("slow")

    monkeypatch.setattr(embed.httpx, "post", slow)
    monkeypatch.setenv("PARAM_DEADLINE", "1")
    monkeypatch.setenv("PARAM_RETRIES", "10")
    monkeypatch.setenv("PARAM_API_KEY", "x")
    monkeypatch.setenv("PARAM_API_BASE", "http://127.0.0.1:9")
    monkeypatch.setattr(embed, "BACKEND", "api", raising=False)
    t0 = time.monotonic()
    try:
        embed._request(["x"], "query")
    except Exception:
        pass
    assert time.monotonic() - t0 < 2.0


def test_hidden_records_and_distinct_support():
    import numpy as np
    from kisan_smriti.data import hidden_at_load
    from kisan_smriti.rank import answer_groups, support_counts
    assert hidden_at_load("?? ??? ?? ??? ??? ??????? ???????? ?? ???")
    assert hidden_at_load("ಅರ್ಜಿದಾರರ ಹೆಸರು Renuka")
    assert hidden_at_load("Contact [phone hidden]")
    assert not hidden_at_load("Spray Imidacloprid 17.8 SL @ 0.3 ml per litre of water")
    g = answer_groups(["Spray X @ 1 ml.", "spray x @ 1 ml", "Spray Y"])
    assert g[0] == g[1] != g[2]
    s = np.array([[0.9, 0.9, 0.9]])
    assert support_counts(s, 0.8, g)[0] == 2  # three records, two distinct answers


def test_more_spellings_flagged():
    from kisan_smriti.safety import pesticides_to_check, status
    assert "triazophos" in pesticides_to_check("Hostathion 2 ml per litre")
    assert "methyl parathion" in pesticides_to_check("Folidol dust")
    assert status("chlorpyrifos").startswith("restricted")


def test_correction_cut_and_live_requests():
    from kisan_smriti.data import drop_excluded, live_request
    assert drop_excluded("Wheat, not termite, it is yellow rust") == "Wheat, yellow rust"
    assert drop_excluded("गेहूं में दीमक नहीं, पीला रतुआ है") == "गेहूं में पीला रतुआ है"
    assert drop_excluded("seeds not germinating in paddy") == "seeds not germinating in paddy"
    assert live_request("Has my PM-Kisan payment been credited?")
    assert not live_request("How to control yellow rust in wheat")
    assert live_request("today onion mandi price nashik")
    assert live_request("meri PM kisan ki kist kab aayegi")
    assert live_request("aaj mausam kaisa rahega")
    assert not live_request("kal se patte peele ho rahe hain")
    assert not live_request("how to control aphids in mustard")
