"""Load and clean Kisan Call Centre records. Rule-based only: no model runs here."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

# Unicode blocks -> ISO 15924 script codes. Script detection is a lookup, not a model.
_BLOCKS = [
    (0x0900, 0x097F, "Deva"), (0x0980, 0x09FF, "Beng"), (0x0A00, 0x0A7F, "Guru"),
    (0x0A80, 0x0AFF, "Gujr"), (0x0B00, 0x0B7F, "Orya"), (0x0B80, 0x0BFF, "Taml"),
    (0x0C00, 0x0C7F, "Telu"), (0x0C80, 0x0CFF, "Knda"), (0x0D00, 0x0D7F, "Mlym"),
    (0x0600, 0x06FF, "Arab"), (0xABC0, 0xABFF, "Mtei"), (0x1C50, 0x1C7F, "Olck"),
]
SCRIPT_NAMES = {
    "Latn": "Latin (English / romanised)", "Deva": "Devanagari (Hindi, Marathi…)",
    "Beng": "Bengali-Assamese", "Guru": "Gurmukhi (Punjabi)", "Gujr": "Gujarati",
    "Orya": "Odia", "Taml": "Tamil", "Telu": "Telugu", "Knda": "Kannada",
    "Mlym": "Malayalam", "Arab": "Perso-Arabic (Urdu…)", "Mtei": "Meitei", "Olck": "Ol Chiki",
}

DROP_QUERY_TYPES = {"Weather", "Market Information", "0", "3", ""}
_CONTACT_ONLY = re.compile(
    r"^(please )?(contact|call|consult|visit|सम्पर्क|संपर्क)\b.{0,80}$", re.IGNORECASE
)
# Personal records (PM-Kisan status dumps with names, villages, account fragments) and
# time-bound status or weather answers that slipped past the QueryType filter.
_PERSONAL = re.compile(
    r"farmer name|father name|aadha+r|registration status|account number|utr no|"
    r"mobile number|home address|\bFTO\b|instal+ment|call after some|payment success|"
    r"किसान का नाम|पिता का नाम|लाभार्थी की स्थिति|आवेदन की स्थिति|घर का पता|मोबाइल नंबर\s*:|\*{4,}\d|"
    r"किस्त|किश्त|पंजीकरण.{0,40}लंबित|आपके खाते|आपका आवेदन|\bOTP\b|X{4,}\d|"
    r"आप ?का पंजीकरण|आपके आवेदन|आपकी .{0,60}राशि|राशि .{0,40}प्राप्त हो जाएगी|"
    r"ಅರ್ಜಿದಾರ|ಫಲಾನುಭವಿಯ ಹೆಸರು|ನೋಂದಣಿ ಸಂಖ್ಯೆ|ਕਿਸਾਨ ਦਾ ਨਾਮ|ખેડૂતનું નામ|அர்ஜிதாரர்|விண்ணப்பதாரர்", re.IGNORECASE)
_WEATHER = re.compile(
    r"cloudy|chance of rain|rainfall|temperature|humidity|wind speed|possibility of rain|drizzle|"
    r"वर्षा की सम्भावना|वर्षा की संभावना|पूर्वानुमान|"
    r"barish ki sambh|barsh?a ki sambh|badal chh?aye|halki barish|halki varsha|"
    r"मौसम|बारिश|तापमान|வானிலை|ਮੌਸਮ|వాతావరణ|ವಾತಾವರಣ|আবহাওয়া|હવામાન", re.IGNORECASE)
# A real address: letters in the domain and a known ending. The old, looser rule also hid
# doses written with "@" (e.g. "Multi K @ 5 g/litre").
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]*[A-Za-z][A-Za-z0-9._%+-]*@[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z][A-Za-z0-9-]*)*"
                    r"\.(?:com|in|org|net|gov|nic|edu|co|ac|res|info)\b", re.IGNORECASE)
# Phone numbers: 10-13 digit runs (with optional +91, spaces or dashes) and STD-style
# numbers. Public toll-free helplines (1800...) are kept, because advisors give them out.
_PHONE = re.compile(r"(?<!\d)(?!1800)(?:\+?91[-\s]?)?\d(?:[-\s]?\d){9,12}(?!\d)|(?<!\d)0\d{2,4}[-\s]\d{6,8}(?!\d)")


def mask_contacts(text: str) -> str:
    """Hide email addresses and phone numbers before anything is shown or stored."""
    return _PHONE.sub("[phone hidden]", _EMAIL.sub("[email hidden]", text))


_THANKS = re.compile(r"(thank|धन्यवाद|ધન્યવાદ|ਧੰਨਵਾਦ|நன்றி)", re.IGNORECASE)


def script_of(text: str) -> str:
    counts: Counter[str] = Counter()
    for ch in text:
        o = ord(ch)
        if ch.isascii():
            if ch.isalpha():
                counts["Latn"] += 1
            continue
        for lo, hi, name in _BLOCKS:
            if lo <= o <= hi:
                counts[name] += 1
                break
    return counts.most_common(1)[0][0] if counts else "None"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()


# Some Tamil records store "கேள்வி: <question> பதில்: <answer>" in the answer field. The
# question part made these records match many unrelated questions (a hub), so only the
# answer after "பதில்" (answer) is kept and embedded.
_QA_PREFIX = re.compile(r"^[\s\-–—.:,|*]*கேள்வி\s*[:：.\-]?.*?பதில்\s*[:：.\-]?\s*", re.DOTALL)


def strip_qa_prefix(ans: str) -> str:
    out = _QA_PREFIX.sub("", ans, count=1)
    return out.strip() if out.strip() else ans


_LIVE = re.compile(
    r"next \d+ hours?|right now|today'?s? (weather|rain|price|rate)|current (price|rate|weather|status)|"
    r"(will|is) it (going to )?rain|mandi (price|rate|bhav) today|aaj ka (mausam|bhav|rate)|abhi barish|"
    r"\bmy (pm[- ]?kisan|payment|instal+ment|claim|application|account|aadhaa?r|loan|kcc|kisan credit card)|"
    r"(been|be|is|was) credited|status of my|check my|when will (my|the) .{0,30}(paid|credited|come)|"
    r"mera (paisa|bhugtan|aavedan|claim|khata)|meri (kist|kisht|kisth)|"
    r"claim status|pmfby.{0,20}(status|claim)|(status|claim).{0,20}pmfby|"
    r"\baaj\b.{0,30}\b(bhav|bhaav|rate|mausam|barish)|mandi.{0,20}\b(bhav|bhaav)\b|"
    r"मेरी किस्त|मेरा पैसा|मेरा आवेदन|मेरा क्लेम|आधार लिंक|भुगतान कब|आज का मौसम|आज का भाव|अभी बारिश|"
    # Added after a manual test run: word order varies ("today onion mandi price", "PM kisan ki kist kab").
    r"\b(today|todays|aaj|tomorrow|kal)\b.{0,40}\b(price|rate|bhav|bhaav|mausam|weather|barish|rain)\b|"
    r"\b(price|rate|bhav|bhaav|weather|mausam)\b.{0,30}\b(today|aaj|now|abhi)\b|"
    r"\b(kist|kisht|instal+ment)\b.{0,25}\b(kab|when|aayegi|aaegi|milegi|credited)\b|"
    r"mausam kaisa|किस्त कब|आज.{0,20}(भाव|दर|मौसम)", re.IGNORECASE)


# Corrections: "not termite, it is yellow rust" / "termite nahi, yellow rust hai" /
# "दीमक नहीं, पीला रतुआ है". An embedding sees both pest names, so the excluded one is cut
# before the question is embedded. Only the explicit "not X, (it is|but) Y" shape is cut:
# "seeds not germinating" has no correction clause and stays as typed.
_CORRECTION = [
    re.compile(r"\b(?:it\s+is\s+|it'?s\s+|its\s+)?not\s+(?:the\s+|a\s+)?[^,.;:!?]{1,40}?\s*[,;:]?\s*"
               r"(?:but\s+)?(?:it\s+is|it'?s|its|actually|rather|instead|but)\b\s*", re.IGNORECASE),
    re.compile(r"(?:\b(?!(?:me|mein|main|ki|ka|ke|mai)\b)[^\s,.;:]+\s+){1,3}(?:nahi|nahin)(?:\s+hai)?\s*[,;:]\s*",
               re.IGNORECASE),
    re.compile(r"(?:(?<![^\s,])(?!(?:में|की|का|के)(?:\s|$))[^\s,.;:।]+\s+){1,3}नहीं(?:\s+है)?\s*[,;:।]\s*"),
]


def drop_excluded(text: str) -> str:
    """Remove a problem the farmer explicitly rules out ("not X, it is Y" -> "Y")."""
    out = text
    for p in _CORRECTION:
        out = p.sub(" ", out, count=1)
    if out == text:
        return text
    return " ".join(out.split()).strip(" ,;:") or text


def live_request(text: str) -> bool:
    """The question asks for live or personal information (today's weather or price, the
    farmer's own payment, claim or application) that past KCC answers cannot verify."""
    return bool(_LIVE.search(text))


def hidden_at_load(ans: str) -> bool:
    """Records never shown or counted: personal data, a garbled text encoding ('????' in
    place of Hindi or Gujarati letters) or an answer that is only a hidden phone or email."""
    if _PERSONAL.search(ans):
        return True
    if ans.count("?") > 0.3 * max(len(ans), 1):
        return True
    rest = ans.replace("[phone hidden]", "").replace("[email hidden]", "")
    return ("hidden]" in ans) and len(re.sub(r"\W", "", rest)) < 15


def usable_mask(answers) -> "np.ndarray":
    import numpy as np
    return np.array([not hidden_at_load(str(a)) for a in answers], dtype=bool)


def is_contact_heavy(ans: str) -> bool:
    """Mostly a referral to a person's (masked) phone number, not advice."""
    rest = ans.replace("[phone hidden]", "").replace("[email hidden]", "")
    return "[phone hidden]" in ans and len(rest.strip()) < 80


def is_useful_answer(ans: str) -> bool:
    if len(ans) < 15 or ans.upper() in {"NA", "N/A", "NONE", "NIL"}:
        return False
    if _CONTACT_ONLY.match(ans):
        return False
    if len(ans.strip()) < 25:  # too short to act on, e.g. "furodon 2gm/lit"
        return False
    if _THANKS.search(ans) and len(ans) < 60:
        return False
    if _PERSONAL.search(ans) or _WEATHER.search(ans):
        return False
    return True


def load_clean(path: str = "data/raw/kcc.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    qt = df["QueryType"].fillna("").astype(str).str.strip()
    df = df[~qt.isin(DROP_QUERY_TYPES) & ~qt.str.fullmatch(r"\d+")].copy()
    for col in ("QueryText", "KccAns", "Crop", "QueryType", "StateName", "DistrictName", "Season", "Category"):
        df[col] = df[col].fillna("").map(norm)
    df = df[df["KccAns"].map(is_useful_answer)]
    df["KccAns"] = df["KccAns"].map(mask_contacts)
    df["QueryText"] = df["QueryText"].map(mask_contacts)
    df = df[df["QueryText"].str.len() >= 8]
    df["dedup_key"] = (df["QueryText"].str.lower() + "||" + df["KccAns"].str.lower())
    df = df.drop_duplicates("dedup_key").drop(columns="dedup_key")
    df["ans_script"] = df["KccAns"].map(script_of)
    df["q_script"] = df["QueryText"].map(script_of)
    df = df[df["ans_script"] != "None"]
    df = df.reset_index(drop=True)
    df.insert(0, "rid", [f"kcc-{i}" for i in range(len(df))])
    return df


def summary_text(row: pd.Series) -> str:
    """The call summary alone, with the crop: names the exact problem asked about."""
    crop = f" ({row['Crop']})" if row["Crop"] and row["Crop"] not in row["QueryText"] else ""
    return f"{row['QueryText']}{crop}"


def doc_text(row: pd.Series) -> str:
    """The text we embed for a record: the call summary plus the expert answer."""
    crop = f" ({row['Crop']})" if row["Crop"] and row["Crop"] not in row["QueryText"] else ""
    return f"{row['QueryText']}{crop}. {row['KccAns']}"[:800]
