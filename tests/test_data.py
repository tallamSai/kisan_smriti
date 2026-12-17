from kisan_smriti.data import is_useful_answer, script_of


def test_script_detection():
    assert script_of("धान में तना छेदक") == "Deva"
    assert script_of("நெல்லில் தண்டுதுளைப்பன்") == "Taml"
    assert script_of("stem borer in paddy") == "Latn"
    assert script_of("1234 !!") == "None"


def test_answer_filter():
    assert not is_useful_answer("NA")
    assert not is_useful_answer("contact KVK")
    assert is_useful_answer("Spray Chlorantraniliprole 0.4 ml per litre of water for stem borer")
