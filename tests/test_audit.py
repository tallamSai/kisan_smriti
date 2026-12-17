import numpy as np
import pandas as pd
import pytest

from kisan_smriti import embed
from kisan_smriti.audit import answer_evidence, build_groups, inspect_group
from kisan_smriti.safety import audit_violation


def record(rid, answer, *, crop="Cotton (Kapas)", category="Fiber Crops", date="2023-11-01", state="GUJARAT"):
    return dict(rid=rid, Crop=crop, Category=category, CreatedOn=date, StateName=state,
                QueryText=f"Problem {rid}", KccAns=answer)


def test_audit_stored_vectors_and_distinct_evidence(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("The audit must never embed text")

    monkeypatch.setattr(embed, "embed_texts", unexpected)
    records = pd.DataFrame([
        record("c", "chlorpyrifos 20 EC 10 ml/l"),
        record("a", "chlorpyrifos 20 EC 2 ml/l"),
        record("b", "Use carbaryl 50% WP 2 g/l"),
        record("d", "Use carbaryl 50% WP 2 g/l", state="PUNJAB"),
        record("e", "Use carbaryl 50% WP 2 g/l for this problem"),
        record("f", "Use carbaryl 50% WP 2 g/l", crop="1037"),
    ])
    vectors = np.tile(np.array([1, 0], dtype=np.float32), (len(records), 1))
    exclusions = {}
    groups = list(build_groups(records, vectors, 0.9, batch=1, exclusions=exclusions))
    assert groups == list(build_groups(records.iloc[::-1], vectors[::-1], 0.9, batch=3))
    assert exclusions == {"numeric_crop_groups_excluded": 1, "numeric_crop_records_excluded": 1}
    clash, = groups
    assert clash["record_ids"] == ["a", "b", "c", "d", "e"]
    assert clash["flags"] == ["dose", "violation"]
    assert clash["violation_record_ids"] == ["b"]
    assert clash["check_record_ids"] == ["a", "c"]
    first, dose = clash["findings"]
    assert first["source_item"] == "I.A.7"
    assert first["source"].endswith("#page=1")
    assert [e["rid"] for e in dose["evidence"]] == ["a", "c"]


def test_gujarat_mealybug_repeated_strength_and_rate_are_not_a_conflict():
    rows = [record(str(i), "Spray profenofos 50% EC 30 ml per pump for mealybug")
            for i in range(4)]
    group = inspect_group("Cotton (Kapas)", rows, 0)
    assert not group["flags"]
    assert len(group["strengths"]) == 1
    dose, = group["dose_ranges"]
    assert dose == dict(chemical="profenofos", percent=50.0, formulation="EC", unit="ml/pump",
                        low=30.0, high=30.0, conflict=False)


def test_dose_conflicts_require_matching_formulation_basis_and_chemical():
    rows = [
        record("a", "chlorpyrifos 20 EC 1–3 ml/l"),
        record("b", "chlorpyrifos 20 EC 2–4 ml/l"),
        record("c", "chlorpyrifos 50 EC 25 ml/l"),
        record("d", "chlorpyrifos 20 EC 25 ml per pump"),
        record("e", "cartap hydrochloride 50% SP 300 g/acre", state="PUNJAB"),
        record("f", "chlorpyrifos 100 ml/l"),
    ]
    assert not inspect_group("Cotton (Kapas)", rows, 0)["flags"]


@pytest.mark.parametrize(("text", "value", "unit"), [
    ("50% SP @ 400 ग्राम प्रति एकड़", 400, "g/acre"),
    ("५०% एस. पी @ ४ प्रति", None, None),
    ("20% ઈ સી ૪ મિલી પ્રતિ પંપ", 4, "ml/pump"),
    ("20 EC ੫ ਗ੍ਰਾਮ ਪ੍ਰਤੀ ਏਕੜ", 5, "g/acre"),
    ("20 EC ௫ மில்லி / லிட்டர்", 5, "ml/l"),
    ("20 EC ౫ మిల్లి లీటర్లు / లీటరు", 5, "ml/l"),
    ("20 EC प्रति लीटर ५ मिलीलीटर", 5, "ml/l"),
    ("20 EC 1 kg per hectare", 404.7, "g/acre"),
    ("20 EC 20 ml / 10 l", 2, "ml/l"),
])
def test_audit_multiscript_strengths_and_rates(text, value, unit):
    _, strengths, doses = answer_evidence(text)
    assert len(strengths) == 1
    form = strengths[0]
    assert form.percent == (50 if form.formulation == "SP" else 20)
    if value is None:
        assert not doses
    else:
        dose, = doses
        assert dose.strength == (form.percent, form.formulation)
        assert dose.unit == unit
        assert dose.low == pytest.approx(value)


def test_rates_belong_to_the_nearest_molecule_in_the_same_clause():
    _, _, doses = answer_evidence(
        "cartap 50% SP or chlorpyrifos 20 EC 2 ml/l. 10 ml/l; monocrotophos 36 SL 5 ml/l"
    )
    assert [d.chemical for d in doses] == ["chlorpyrifos", "", "monocrotophos"]
    assert [d.strength for d in doses] == [(20, "EC"), None, (36, "SL")]


def test_water_and_a_different_formulation_do_not_inherit_a_previous_dose():
    _, _, doses = answer_evidence(
        "Chlorpyrifos 20 EC 400 ml/acre 200 litre water; chlorpyrifos 20 EC 1.25 l/ha "
        "Fipronil 80% WG 50 g/ha Flubendiamide 20% WG 125 g/ha"
    )
    assert [(d.chemical, d.unit) for d in doses] == [
        ("chlorpyrifos", "ml/acre"), ("chlorpyrifos", "ml/acre"),
        ("", "g/acre"), ("", "g/acre"),
    ]

def test_ppqs_audit_uses_crop_category_date_and_recommendation():
    assert audit_violation("monocrotophos", "Paddy (Dhan)", "Cereals", "2023-11-01") is None
    vegetable = audit_violation("monocrotophos", "Tomato", "Vegetables", "2023-11-01")
    assert vegetable.item == "III.13"
    assert vegetable.effective == "2005-10-10"
    assert audit_violation("chlorpyrifos", "Citrus", "Fruits", "2023-10-03") is None
    assert audit_violation("chlorpyrifos", "Citrus", "Fruits", "2023-10-04").item == "III.4"
    assert audit_violation("trifluralin", "Wheat", "Cereals", "2023-11-01") is None
    assert audit_violation("trifluralin", "Paddy (Dhan)", "Cereals", "2023-11-01").item == "III.16"
    assert audit_violation("aluminium phosphide", "Wheat", "Cereals", "2023-11-01") is None
    assert audit_violation("carbaryl", "Wheat", "Cereals", "") is None
    assert audit_violation("BHC", "Wheat", "Cereals", "").effective == "unspecified"
    group = inspect_group("Cotton (Kapas)", [record("a", "Do not spray carbaryl 50% WP 2 g/l.")], 0)
    assert not group["flags"]
    assert group["check_record_ids"] == ["a"]


def test_spray_water_volume_is_never_a_dose():
    # Regression: "200 लीटर पानी" (200 litres of water) was read as 200,000 ml/acre of triazophos.
    _, _, doses = answer_evidence(
        "श्रीमान जी ट्रायजोफास् 40% ईसी 300 से 400 एम एल प्रति एकड़ 200 लीटर पानी का घोल बनाकर स्प्रे करें"
    )
    assert [(d.chemical, d.unit, d.low, d.high) for d in doses] == [("triazophos", "ml/acre", 300.0, 400.0)]
    _, _, doses = answer_evidence("Chlorpyriphos 20 % EC @ 400 - 500 ml per acre mix with 150 - 200 litre of water")
    assert [(d.low, d.high) for d in doses] == [(400.0, 500.0)]
