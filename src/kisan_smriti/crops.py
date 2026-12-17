"""Crop names from archive word counts and a small, individually curated name list."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from kisan_smriti.data import usable_mask

# The 20 most frequent named crops; the archive label "Others" is not a crop name.
CURATED = {
    "Paddy (Dhan)": "paddy dhan chawal",  # Archive label and Hindi rice names.
    "Wheat": "wheat gehu gehun gahu",  # Archive label, Hindi gehū̃ and Marathi gahū.
    "Cotton (Kapas)": "cotton kapas",  # Archive label and Hindi/Gujarati kapās.
    "Chillies": "chillies chilli chili mirchi mirapa మిరప మిరపలో మిరపలోని",  # Hindi mirchī; Telugu mirapa and locative forms.
    "Groundnut (pea nut/mung phalli)": "groundnut moongphali mungphali",  # Archive label and Hindi mūṅgphalī.
    "Brinjal": "brinjal baingan begun",  # Archive label, Hindi baiṅgan and Bengali begun.
    "Tomato": "tomato tamatar",  # Archive label and Hindi ṭamāṭar.
    "Onion": "onion pyaz pyaaz kanda",  # Archive label, Hindi pyāz and Marathi kāndā.
    "Bengal Gram (Gram/Chick Pea/Kabuli/Chana)": "chana chickpea",  # Hindi name in archive label and English chickpea.
    "Mustard": "mustard sarson rai",  # Archive label and Hindi sarsoṅ / rāī.
    "Mango": "mango aam amba",  # Archive label, Hindi ām and Marathi āmbā.
    "Sugarcane (Noble Cane)": "sugarcane ganna usaa",  # Archive label, Hindi gannā and Marathi ūs.
    "Maize (Makka)": "maize makka makki",  # Archive label and Hindi makkā / makkī.
    "Black Gram (urd bean)": "urd urad",  # Archive label and Hindi uṛad.
    "Potato": "potato aloo alu batata",  # Archive label, Hindi ālū and Marathi baṭāṭā.
    "Green Gram (Moong Bean/ Moong)": "moong mung",  # Romanisations of the archive's Hindi mūṅg.
    "Soybean (bhat)": "soybean soyabean",  # English spelling variants from the archive.
    "Bhindi(Okra/Ladysfinger)": "bhindi okra vendakkai",  # Archive label and Tamil veṇṭaikkāy.
    "Cumin": "cumin jeera jira",  # Archive label and Hindi jīrā.
    "Sesame (Gingelly/Til)/Sesamum": "sesame gingelly til ellu",  # Archive label and Tamil/Kannada eḷḷu.
    "Bovine(Cow,Buffalo)": "bhains bhainsa bhens buffalo cow gaay gai",  # Hindi bhaiṃs, gāy; added after testing.
}

# Everyday crop names in Indian scripts (Hindi, Marathi, Punjabi, Gujarati, Tamil, Telugu, Bengali/Assamese,
# Kannada, Odia, Malayalam). Archive-mined words miss inflected native forms such as Marathi
# "कांद्यावर" (on the onion) or Odia "ଧାନରେ" (in paddy), so these names also match as word prefixes
# (see named_crop). Added after a manual test run where such questions returned other crops.
CURATED_NATIVE = {
    "Paddy (Dhan)": "धान भात ਝੋਨਾ ਝੋਨੇ ਧਾਨ ધાન ડાંગર நெல் வரி వరి ধান ಭತ್ತ ଧାନ നെല്ല",
    "Wheat": "गेहूं गेहूँ गहू ਕਣਕ ઘઉં கோதுமை గోధుమ গম ಗೋಧಿ ଗହମ ഗോതമ്പ",
    "Cotton (Kapas)": "कपास कापूस ਨਰਮਾ ਨਰਮੇ ਕਪਾਹ કપાસ பருத்தி పత్తి কাপাস ಹತ್ತಿ କପା പരുത്തി",
    "Onion": "प्याज कांदा कांद्या ਪਿਆਜ਼ ਪਿਆਜ ડુંગળી வெங்காய ఉల్లి পেঁয়াজ ಈರುಳ್ಳಿ ପିଆଜ ഉള്ളി",
    "Potato": "आलू बटाटा ਆਲੂ બટાકા உருளை బంగాళ আলু ಆಲೂಗಡ್ಡೆ ଆଳୁ ഉരുളക്കിഴങ്ങ",
    "Tomato": "टमाटर टोमॅटो ਟਮਾਟਰ ટામેટા தக்காளி టమాట টমেটো ಟೊಮ್ಯಾಟೊ ଟମାଟୋ തക്കാളി",
    "Chillies": "मिर्च मिरची ਮਿਰਚ મરચ மிளகாய் মরিচ লংকা ಮೆಣಸಿನ ଲଙ୍କା മുളക",
    "Brinjal": "बैंगन वांगी वांग्या ਬੈਂਗਣ રીંગણ கத்தரி వంకాయ বেগুন ಬದನೆ ବାଇଗଣ വഴുതന",
    "Sugarcane (Noble Cane)": "गन्ना गन्ने ऊस ਗੰਨਾ ਗੰਨੇ શેરડી கரும்பு చెరకు আখ ಕಬ್ಬು ଆଖୁ കരിമ്പ",
    "Maize (Makka)": "मक्का ਮੱਕੀ મકાઈ மக்காச்சோள మొక్కజొన్న ভুট্টা ಮೆಕ್ಕೆಜೋಳ ମକା ചോളം",
    "Groundnut (pea nut/mung phalli)": "मूंगफली भुईमूग ਮੂੰਗਫਲੀ મગફળી நிலக்கடலை వేరుశెనగ চীনাবাদাম ಶೇಂಗಾ ಕಡಲೆಕಾಯಿ ଚିନାବାଦାମ നിലക്കടല",
    "Soybean (bhat)": "सोयाबीन ਸੋਇਆਬੀਨ સોયાબીન சோயா సోయా সয়াবিন ಸೋಯಾ ସୋୟାବିନ",
    "Mustard": "सरसों मोहरी ਸਰ੍ਹੋਂ ਸਰੋਂ રાયડો கடுகு ఆవాలు সরিষা ಸಾಸಿವೆ ସୋରିଷ കടുക",
    "Coconut": "नारियल नारळ ਨਾਰੀਅਲ નાળિયેર தென்னை தேங்காய் కొబ్బరి নারকেল ತೆಂಗು ತೆಂಗಿನ ನಡ଼ିଆ ନଡ଼ିଆ തെങ്ങ നാളികേര",
    "Arecanut": "सुपारी ਸੁਪਾਰੀ સોપારી பாக்கு వక్క সুপারি ಅಡಿಕೆ ଗୁଆ കവുങ്ങ അടയ്ക്ക",
    "Banana": "केला केळी ਕੇਲਾ કેળ வாழை అరటి কলা ಬಾಳೆ କଦଳୀ വാഴ",
    "Pea (Vegetable)": "मटर वाटाणा ਮਟਰ વટાણા பட்டாணி బఠాణీ মটর ಬಟಾಣಿ ମଟର പട്ടാണി",
    "Mango": "आंबा ਅੰਬ કેરી மாம்பழ మామిడి আম ಮಾವು ଆମ୍ବ മാവ",
    "Bovine(Cow,Buffalo)": "भैंस गाय ਮੱਝ ਗਾਂ ભેંસ ગાય எருமை பசு గేదె ఆవు মহিষ গরু ಎಮ್ಮೆ ಹಸು ମଇଁଷି ଗାଈ എരുമ പശു",
}


def words(text: str) -> set[str]:
    """Keep combining marks inside words in all scripts."""
    normalised = unicodedata.normalize("NFKC", text).casefold()
    return set("".join(c if unicodedata.category(c)[0] in "LM" else " " for c in normalised).split())


def word_counts(records):
    counts = defaultdict(Counter)
    query_counts = defaultdict(Counter)
    for crop, question, answer in records.loc[
        usable_mask(records["KccAns"]), ["Crop", "QueryText", "KccAns"]
    ].fillna("").itertuples(index=False, name=None):
        query = words(question)
        for word in query | words(answer):
            counts[word][crop] += 1
        for word in query:
            query_counts[word][crop] += 1
    return counts, query_counts


def aliases_from_counts(counts, query_counts, min_count: int, ratio: float) -> dict[str, str]:
    aliases = {}
    for word, crops in counts.items():
        crop, freq = crops.most_common(1)[0]
        if (crop and crop != "Others" and not crop.isdecimal() and len(word) >= 3
                and freq >= min_count and query_counts[word][crop] >= min_count
                and freq >= ratio * crops.total()):
            aliases[word] = crop
    aliases.update((word, crop) for crop, names in CURATED.items() for word in names.split())
    aliases.update((word, crop) for crop, names in CURATED_NATIVE.items() for word in words(names))
    return aliases


_NATIVE_STEMS: dict[str, str] = {}


def _native_stems() -> dict[str, str]:
    """Curated native-script names (without a final vowel sign or virama) for prefix matching."""
    if not _NATIVE_STEMS:
        for crop, names in CURATED_NATIVE.items():
            for word in words(names):
                stem = word.rstrip("".join(c for c in word if unicodedata.category(c) == "Mn"))
                stem = stem if len(stem) >= 3 else word  # "আলু" stays whole: "আল" is too short
                if len(stem) >= 3:
                    _NATIVE_STEMS[stem] = crop
    return _NATIVE_STEMS


def named_crop(text: str, aliases: dict[str, str]) -> str | None:
    found = words(text)
    crops = {aliases[w] for w in found if w in aliases}
    if not crops:
        # Inflected native forms: "कांद्यावर" starts with "कांद्य", "ଧାନରେ" with "ଧାନ".
        crops = {crop for w in found if not w.isascii()
                 for stem, crop in _native_stems().items() if w.startswith(stem)}
    return next(iter(crops)) if len(crops) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--min-count", type=int, required=True)
    parser.add_argument("--ratio", type=float, required=True)
    args = parser.parse_args()
    records = pd.read_parquet(args.index_dir / "records.parquet")
    aliases = aliases_from_counts(*word_counts(records), args.min_count, args.ratio)
    (args.index_dir / "crop_aliases.json").write_text(
        json.dumps(aliases, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
