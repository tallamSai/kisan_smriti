"""Show an answer in the reader's own letters, with no model.

Indian scripts in Unicode share one layout: each Brahmi-derived block (Devanagari, Bengali,
Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam) puts the same sound at the same
offset. Rewriting a Gujarati answer in Telugu letters is therefore a table lookup, done here
with fixed rules: no model, no network call. The words stay the original language's words,
so a small fixed list swaps common farm words (spray, water, seed, crop, ...) into the
reader's language. Chemical names, doses and units carry over unchanged in meaning.

This is not translation. The app labels it as "the original answer, in your letters".
"""

from __future__ import annotations

import re
import unicodedata

BASE = {"Deva": 0x0900, "Beng": 0x0980, "Guru": 0x0A00, "Gujr": 0x0A80, "Orya": 0x0B00,
        "Taml": 0x0B80, "Telu": 0x0C00, "Knda": 0x0C80, "Mlym": 0x0D00}

LANG_NAME = {"Deva": "Hindi", "Beng": "Bengali", "Guru": "Punjabi", "Gujr": "Gujarati", "Orya": "Odia",
             "Taml": "Tamil", "Telu": "Telugu", "Knda": "Kannada", "Mlym": "Malayalam", "Latn": "English"}

# Offsets (relative to the block start) that some scripts lack, and the nearest sound that exists.
_FALLBACK = {
    0x29: 0x28,  # NNNA -> NA
    0x31: 0x30,  # RRA -> RA
    0x34: 0x33,  # LLLA -> LLA
    0x33: 0x32,  # LLA -> LA (Bengali, Gurmukhi without LLA)
    0x35: 0x2C,  # VA -> BA (Bengali has no VA)
    0x37: 0x36,  # SSA -> SHA (Gurmukhi)
    0x0E: 0x0F, 0x12: 0x13, 0x46: 0x47, 0x4A: 0x4B,  # short e/o -> e/o
    0x0C: 0x0B,  # vocalic L -> vocalic R
}
# Tamil has one letter per place of articulation: aspirated and voiced stops fold together.
_TAMIL = {0x16: 0x15, 0x17: 0x15, 0x18: 0x15, 0x1B: 0x1A, 0x1D: 0x1C, 0x20: 0x1F, 0x21: 0x1F,
          0x22: 0x1F, 0x25: 0x24, 0x26: 0x24, 0x27: 0x24, 0x2B: 0x2A, 0x2C: 0x2A, 0x2D: 0x2A,
          0x0F: 0x0F, 0x13: 0x13}
_TAMIL_TEXT = {0x02: "ம்", 0x01: "ம்", 0x0B: "ரு", 0x43: "்ரு", 0x3C: ""}  # anusvara, R vowel, nukta
_GURU_TEXT = {0x0B: "ਰਿ", 0x43: "੍ਰਿ"}  # Gurmukhi has no vocalic R

# Simple romanisation by Devanagari offset, for readers who type in English letters.
_LAT_CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh", 0x1C: "j",
             0x1D: "jh", 0x1E: "ny", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t",
             0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b",
             0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "zh",
             0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h"}
_LAT_VOW = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ee", 0x09: "u", 0x0A: "oo", 0x0B: "ri", 0x0E: "e",
            0x0F: "e", 0x10: "ai", 0x12: "o", 0x13: "o", 0x14: "au"}
_LAT_SIGN = {0x3E: "aa", 0x3F: "i", 0x40: "ee", 0x41: "u", 0x42: "oo", 0x43: "ri", 0x46: "e", 0x47: "e",
             0x48: "ai", 0x4A: "o", 0x4B: "o", 0x4C: "au"}
_VIRAMA, _ANUSVARA, _CANDRA, _VISARGA, _NUKTA = 0x4D, 0x02, 0x01, 0x03, 0x3C

# Common farm words: concept -> words that mean it in each script (first = the word to show).
_GLOSSARY = {
    "spray": {"Deva": ["छिड़काव", "छिडकाव", "फवारणी", "स्प्रे"], "Gujr": ["છંટકાવ"], "Guru": ["ਛਿੜਕਾਅ", "ਸਪਰੇਅ"],
              "Beng": ["স্প্রে"], "Taml": ["தெளிப்பு", "தெளிக்கவும்", "தெளிக்க"], "Telu": ["పిచికారీ", "పిచికారి"],
              "Knda": ["ಸಿಂಪಡಣೆ", "ಸಿಂಪಡಿಸಿ"], "Orya": ["ସ୍ପ୍ରେ"], "Mlym": ["തളിക്കൽ", "തളിക്കുക"], "Latn": ["spray"]},
    "water": {"Deva": ["पानी", "पाणी"], "Gujr": ["પાણી"], "Guru": ["ਪਾਣੀ"], "Beng": ["জল", "পানি"],
              "Taml": ["தண்ணீர்", "நீர்"], "Telu": ["నీరు", "నీటి"], "Knda": ["ನೀರು", "ನೀರಿನ"], "Orya": ["ପାଣି"],
              "Mlym": ["വെള്ളം"], "Latn": ["water"]},
    "seed": {"Deva": ["बीज", "बियाणे"], "Gujr": ["બીજ"], "Guru": ["ਬੀਜ"], "Beng": ["বীজ"], "Taml": ["விதை"],
             "Telu": ["విత్తనం", "విత్తన"], "Knda": ["ಬೀಜ"], "Orya": ["ବିହନ"], "Mlym": ["വിത്ത്"], "Latn": ["seed"]},
    "fertilizer": {"Deva": ["खाद", "खत"], "Gujr": ["ખાતર"], "Guru": ["ਖਾਦ"], "Beng": ["সার"], "Taml": ["உரம்"],
                   "Telu": ["ఎరువు", "ఎరువులు"], "Knda": ["ಗೊಬ್ಬರ"], "Orya": ["ସାର"], "Mlym": ["വളം"],
                   "Latn": ["fertilizer"]},
    "crop": {"Deva": ["फसल", "फसलों", "पीक"], "Gujr": ["પાક", "પાકમાં", "પાકની", "પાકના", "પાકને"], "Guru": ["ਫਸਲ", "ਫ਼ਸਲ"], "Beng": ["ফসল"], "Taml": ["பயிர்"],
             "Telu": ["పంట"], "Knda": ["ಬೆಳೆ"], "Orya": ["ଫସଲ"], "Mlym": ["വിള"], "Latn": ["crop"]},
    "days": {"Deva": ["दिन", "दिवस"], "Gujr": ["દિવસ"], "Guru": ["ਦਿਨ"], "Beng": ["দিন"], "Taml": ["நாட்கள்", "நாள்"],
             "Telu": ["రోజులు", "రోజుల"], "Knda": ["ದಿನ"], "Orya": ["ଦିନ"], "Mlym": ["ദിവസം"], "Latn": ["days"]},
    "control": {"Deva": ["नियंत्रण", "रोकथाम"], "Gujr": ["નિયંત્રણ"], "Guru": ["ਰੋਕਥਾਮ"], "Beng": ["নিয়ন্ত্রণ", "দমন"],
                "Taml": ["கட்டுப்பாடு", "கட்டுப்படுத்த"], "Telu": ["నియంత్రణ", "నివారణ"], "Knda": ["ನಿಯಂತ್ರಣ"],
                "Orya": ["ନିୟନ୍ତ୍ରଣ"], "Mlym": ["നിയന്ത്രണം"], "Latn": ["control"]},
    "and": {"Deva": ["और", "एवं", "आणि", "व"], "Gujr": ["અને"], "Guru": ["ਅਤੇ"], "Beng": ["এবং"], "Taml": ["மற்றும்"],
            "Telu": ["మరియు"], "Knda": ["ಮತ್ತು"], "Orya": ["ଏବଂ"], "Mlym": ["ഒപ്പം"], "Latn": ["and"]},
}
_TOKEN = re.compile(r"(\s+|[.,;:!?()\[\]/|।॥-])")


def script_of(text: str) -> str:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for s, b in BASE.items():
            if b <= cp < b + 0x80:
                counts[s] = counts.get(s, 0) + 1
                break
    return max(counts, key=counts.get) if counts else "Latn"


def _exists(cp: int) -> bool:
    return unicodedata.name(chr(cp), "") != ""


_NO_SHORT_E = {"Deva", "Beng", "Guru", "Gujr", "Orya"}  # these readers know only one e and one o
_NO_NUKTA = {"Taml", "Telu", "Knda", "Mlym"}


def _split_nukta(text: str) -> str:
    """Split only precomposed nukta letters (क़ -> क + ़); keep two-part vowels such as ொ whole."""
    out = []
    for ch in text:
        d = unicodedata.decomposition(ch).split()
        if len(d) == 2 and not d[0].startswith("<") and unicodedata.name(chr(int(d[1], 16)), "").endswith("NUKTA"):
            out += [chr(int(d[0], 16)), chr(int(d[1], 16))]
        else:
            out.append(ch)
    return "".join(out)


# Letters past offset 0x70 differ per script: rewrite them as shared offsets first.
_SPECIAL = {
    "Guru": {0x70: [0x02], 0x71: []},             # tippi -> nasal; addak (doubling) is dropped
    "Beng": {0x70: [0x30], 0x71: [0x35]},         # Assamese ra, wa
    "Orya": {0x71: [0x35]},                       # wa
    "Mlym": {0x7A: [0x23, 0x4D], 0x7B: [0x28, 0x4D], 0x7C: [0x30, 0x4D],  # chillu letters
             0x7D: [0x32, 0x4D], 0x7E: [0x33, 0x4D], 0x7F: [0x15, 0x4D]},
}


def _offsets(ch: str, src: str) -> list[int] | None:
    off = ord(ch) - BASE[src]
    if not (0 <= off < 0x80) or ch in "।॥":
        return None
    if off in _SPECIAL.get(src, {}):
        return _SPECIAL[src][off]
    if off >= 0x70 and src != "Deva":
        return []  # script-specific signs with no counterpart
    return [off]


def _char(off: int, target: str) -> str | None:
    """The target-script text for one source offset, or None if there is no counterpart."""
    if 0x66 <= off <= 0x6F:
        return str(off - 0x66)  # digits: plain 0-9 read everywhere
    if off == _NUKTA and target in _NO_NUKTA:
        return ""
    if target in _NO_SHORT_E and off in (0x0E, 0x12, 0x46, 0x4A):
        off = _FALLBACK[off]
    if target == "Guru" and off == _ANUSVARA:
        return "ੰ"  # Punjabi writes the nasal with tippi
    if target == "Taml":
        if off in _TAMIL_TEXT:
            return _TAMIL_TEXT[off]
        off = _TAMIL.get(off, off)
    if target == "Guru" and off in _GURU_TEXT:
        return _GURU_TEXT[off]
    base = BASE[target]
    for o in (off, _FALLBACK.get(off), _FALLBACK.get(_FALLBACK.get(off, -1))):
        if o is not None and _exists(base + o):
            return chr(base + o)
    return None


def _to_indic(text: str, src: str, target: str) -> str:
    sb = BASE[src]
    out = []
    for ch in _split_nukta(text):
        offs = _offsets(ch, src)
        if offs is None:
            out.append(ch)
            continue
        for off in offs:
            mapped = _char(off, target)
            out.append(mapped if mapped is not None else chr(sb + off))
    return "".join(out)


def _to_latin(text: str, src: str) -> str:
    sb = BASE[src]
    out: list[str] = []
    chars = [chr(sb + o) for ch in _split_nukta(text)
             for o in (_offsets(ch, src) if _offsets(ch, src) is not None else [ord(ch) - sb])]
    for k, ch in enumerate(chars):
        off = ord(ch) - sb
        if not (0 <= off < 0x80):
            out.append(ch)
            continue
        nxt = ord(chars[k + 1]) - sb if k + 1 < len(chars) else -1
        if src == "Taml":
            off = {0x16: 0x15}.get(off, off)
        if off in _LAT_CONS:
            out.append(_LAT_CONS[off])
            if nxt not in _LAT_SIGN and nxt != _VIRAMA and nxt != _NUKTA:
                out.append("a")
        elif off in _LAT_VOW:
            out.append(_LAT_VOW[off])
        elif off in _LAT_SIGN:
            out.append(_LAT_SIGN[off])
        elif off in (_ANUSVARA, _CANDRA):
            out.append("n")
        elif off == _VISARGA:
            out.append("h")
        elif 0x66 <= off <= 0x6F:
            out.append(str(off - 0x66))
        elif ch in "।॥":
            out.append(".")
    s = "".join(out)
    return re.sub(r"(?<=[a-z]{2})a\b", "", s)  # drop the silent final "a" (kapasa -> kapas)


def _glossary(src: str, target: str) -> list[tuple[str, str]]:
    pairs = []
    for words in _GLOSSARY.values():
        if src in words and target in words:
            pairs += [(w, words[target][0]) for w in words[src]]
    return sorted(pairs, key=lambda p: -len(p[0]))


def convert(text: str, target: str) -> tuple[str, str]:
    """Return (text in the target script, source script). Unchanged if already readable."""
    src = script_of(text)
    if src == target or src == "Latn" or (target not in BASE and target != "Latn"):
        return text, src
    gloss = dict(_glossary(src, target))
    parts = []
    for tok in _TOKEN.split(text):
        word = gloss.get(tok)
        if word is None and len(tok) > 3:
            # An inflected form: "छिड़काव" in "छिड़कावा" still means spray.
            word = next((w2 for w, w2 in gloss.items() if len(w) >= 4 and tok.startswith(w)), None)
        if word is not None:
            parts.append(word)
        elif target == "Latn":
            parts.append(_to_latin(tok, src))
        else:
            parts.append(_to_indic(tok, src, target))
    return "".join(parts), src
