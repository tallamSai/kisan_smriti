from kisan_smriti.script_convert import convert, script_of


def test_gujarati_answer_in_telugu_letters_keeps_dose_and_swaps_farm_words():
    text, src = convert("કપાસના પાકમાં ક્લોરોપાયરીફોસ ૫૦% 40 મિલી/પંપ છંટકાવ કરવો", "Telu")
    assert src == "Gujr"
    assert script_of(text) == "Telu"
    assert "50%" in text and "40" in text          # doses survive, digits become 0-9
    assert "పిచికారీ" in text and "పంట" in text     # spray, crop in Telugu words


def test_tamil_two_part_vowels_stay_whole():
    text, _ = convert("குளோர்பைரிபாஸ் தெளிக்கவும்", "Deva")
    assert "क्लो" not in text and "ोर्" in text
    assert "छिड़काव" in text


def test_punjabi_tippi_becomes_nasal_not_a_symbol():
    text, _ = convert("ਗੁਲਾਬੀ ਸੁੰਡੀ ਦੀ ਰੋਕਥਾਮ", "Deva")
    assert "॰" not in text and "सुंडी" in text


def test_same_script_and_english_are_left_alone():
    assert convert("गेहूं में दीमक", "Deva")[0] == "गेहूं में दीमक"
    assert convert("Spray 2 ml per litre", "Telu")[0] == "Spray 2 ml per litre"


def test_romanised_reader_gets_english_letters():
    text, _ = convert("गेहूं में दीमक का नियंत्रण", "Latn")
    assert text.isascii() and "control" in text


def test_safety_notes_exist_in_every_reader_language():
    from kisan_smriti.warnings_i18n import NOTES, note
    for script, notes in NOTES.items():
        assert set(notes) == {"banned", "restricted", "check", "old"}, script
        assert "chlorpyrifos" in note("restricted", script, chem="chlorpyrifos")
        assert "6" in note("old", script, n=6)
    assert note("banned", "Latn", chem="x") == ""
