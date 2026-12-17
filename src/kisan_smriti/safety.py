"""Pesticides an advisor must check before repeating an old answer.

STATUS comes from the official "List of pesticides which are banned, refused registration
and restricted in use" (Directorate of Plant Protection, Quarantine & Storage, updated
31.03.2024): https://ppqs.gov.in/sites/default/files/list_of_pesticides_which_are_banned_refused_registration_and_restricted_in_use_0.pdf
Molecules not on that list (paraquat, glyphosate) are only flagged "check registration".
Rules change after that date, so every flag still asks the advisor to confirm (CIB&RC).
Names are matched in English and in the Indian scripts of the archive, using spellings
found in the records.
"""

import re
from dataclasses import dataclass
from datetime import date

# One entry per molecule: English forms first, then Indian-script stems (no word boundaries,
# because Indian-script words often carry attached case endings).
MOLECULES = {
    "chlorpyrifos": r"chlorpyri?ph?os|chlorpyrifos|chloropyriphos|chlorophyriphos|dursban|"
                    r"क्लोरपाय|क्लोरोपाय|ક્લોરપાય|ક્લોરોપાય|ક્લોરોપાઈ|ਕਲੋਰਪਾਈ|குளோர்பைரி|క్లోరిపైరి|క్లోర్పైరి|ক্লোরপাইরি",
    "methoxy ethyl mercury chloride (MEMC)": r"methoxy ?ethyl ?mercury|\bmemc\b|emisan|एमिसान|इमिसान",
    "trifluralin": r"trifluralin|treflan|ट्राइफ्लुरालिन",
    "trichlorfon": r"trichlorfon|dipterex",
    "linuron": r"linuron|afalon",
    "BHC": r"\bBHC\b|benzene hexachloride|\bHCH\b|बीएचसी|बी\.एच\.सी",
    "methomyl": r"methomyl|lannate|मेथोमिल|मिथोमिल|મેથોમાઈલ|మిథోమిల్",
    "alachlor": r"alachlor|\blasso\b|एलाक्लोर|ऐलाक्लोर|अलाक्लोर",
    "diazinon": r"diazinon|डायजिनॉन|डाइजिनॉन",
    "fenthion": r"fenthion|lebaycid|फेंथियान|फेन्थियान",
    "thiometon": r"thiometon|ekatin",
    "tridemorph": r"tridemorph|calixin|कैलिक्सिन",
    "dinocap": r"dinocap|karathane|कैराथेन",
    "fenarimol": r"fenarimol",
    "monocrotophos": r"monocrotophos|monocrotofos|monocrotophas|मोनोक्रोटोफ|મોનોક્રોટોફ|ਮੋਨੋਕਰੋਟੋਫ|மோனோகுரோட|மோனோக்ரோட|మొనోక్రోటో|మోనోక్రోటో|మోనొక్రోటో|মনোক্রোটো|nuvacron|नुवाक्रॉन|नुवाक्रान",
    "phorate": r"phorate|phoret|thimet|फोरेट|ફોરેટ|ਫੋਰੇਟ|போரேட்|ఫోరేట్|ফোরেট|थ[िी]मेट|थायमेट|ਥਿਮੇਟ|થીમેટ",
    "carbofuran": r"carbofuran|furadan|கார்போப்யுரான்|கார்போபியூரான்|कार्बोफ्यूरान|कार्बोफ्युरान|कार्बोफुरान|કર્બોફ્યુરાન|કાર્બોફ્યુરાન|ਕਾਰਬੋਫੂਰਾਨ|ਕਾਰਬੋਫਿਊਰਾਨ|கார்போபியூரான்|கார்போஃபியூரான்|కార్బోఫ్యూరాన్|কার্বোফুরান",
    "dichlorvos (DDVP)": r"dichlorvos|ddvp|nuvan|डीडीवीपी|डाइक्लोरवास|डाईक्लोरवास|ડીડીવીપી|ડાયક્લોરવોસ|டைகுளோர்வ|డైక్లోర్వా|नुवान|नुव्हान|ਨੁਵਾਨ|નુવાન|నువాన్|डा[इईय]क्लोर(?:वो|वा|व्ह)|ਡੈਕਲੋਰਵਾ",
    "carbaryl": r"carbaryl|sevin|ਸੇਵਿਨ|ਕਾਰਬਾਰੀਲ|ਕਾਰਬਰਿਲ|कार्बेरिल|कार्बारिल|કાર્બારીલ|કાર્બારિલ|కార్బరి?ల్",
    "phosphamidon": r"phosphamidon|फॉस्फामिडॉन|फास्फामिडान|फॉस्फामिडान|ફોસ્ફામિડોન|ਫੋਸਫੋਮਿਡੋਨ",
    "triazophos": r"tr[iy]?[iy]?azoph?os|trizophos|hostathion|ट्रा[यइई]?[जझ]ो|ट्रा[यइई]?[जझ]ोफ|ટ્રા[યઇઈ]?[જઝ]ોફ|ਟ੍?ਰਾ[ਇਈ]ਜ਼?ੋਫ|ట్ర[ైయా]+జోఫ|டிரை?ய?சோபா|ட்ரைஅசோபா",
    "aluminium phosphide": r"alumin(?:i)?um phosphide|celphos|sulphas|सल्फास|सेल्फास|फास्फाइड|फॉस्फाइड|ફોસ્ફાઈડ|ફોસ્ફાઇડ|સેલ્ફોસ|ਫਾਸਫਾਈਡ|ਸੈਲਫਾਸ|செல்பாஸ்|பாஸ்பைடு|ফসফাইড",
    "endosulfan": r"endosulfan|एंडोसल्फान|एण्डोसल्फान|એન્ડોસલ્ફાન",
    "methyl parathion": r"methyl parathion|parathion|folidol|metacid|फॉलिडोल|फोलिडोल|पैराथियान|पैराथियॉन|પેરાથીઓન",
    "benomyl": r"benomyl|बेनोमिल",
    "dicofol": r"dicofol|डाइकोफॉल",
    "paraquat": r"paraquat|gramoxone|पैराक्वाट|ग्रामोक्सोन|పారాక్వా|గ్రామోక్సో|પેરાક્વા|பாராகுவா|पॅराक्व",
    "glyphosate": r"glyphosate|round ?up|ग्लाइफोसेट|ग्लायफोसेट|ગ્લાયફોસેટ|గ్లైఫో|கிளைபோச|ग्लाइफोसे",
}
_PATTERNS = {name: re.compile(p, re.IGNORECASE) for name, p in MOLECULES.items()}


PPQS_LIST = ("https://ppqs.gov.in/sites/default/files/"
             "list_of_pesticides_which_are_banned_refused_registration_and_restricted_in_use_0.pdf")
UNSPECIFIED = "unspecified"


@dataclass(frozen=True)
class Restriction:
    status: str
    scope: tuple[str, ...]
    effective: str
    item: str
    page: int
    note: str = ""
    crops: tuple[str, ...] = ()
    category: str = ""
    except_crop: str = ""

    @property
    def source(self) -> str:
        return f"{PPQS_LIST}#page={self.page}" if self.page else ""


# Dates follow the cited PPQS entry. For the three compounds also in I.B, use
# the later, explicitly use-specific order in I.B for historical audit findings.
_BANS = {
    "alachlor": ("I.A.1", 1, "2018-08-08"),
    "BHC": ("I.A.4", 1, UNSPECIFIED),
    "benomyl": ("I.A.5", 1, "2018-08-08"),
    "carbaryl": ("I.A.7", 1, "2018-08-08"),
    "diazinon": ("I.A.12", 1, "2018-08-08"),
    "dichlorvos (DDVP)": ("I.A.14 / I.B.2", 2, "2020-03-20"),
    "dicofol": ("I.A.15", 1, "2023-10-03"),
    "dinocap": ("I.A.17", 1, "2023-10-03"),
    "endosulfan": ("I.A.18", 1, "2011-05-13"),  # Printed as Endosulfron in the list.
    "fenarimol": ("I.A.23", 1, "2018-08-08"),
    "fenthion": ("I.A.24", 1, "2018-08-08"),
    "linuron": ("I.A.27", 1, "2018-08-08"),
    "methomyl": ("I.A.30", 1, "2023-10-03"),
    "methoxy ethyl mercury chloride (MEMC)": ("I.A.31", 1, "2018-08-08"),
    "methyl parathion": ("I.A.32", 1, "2018-08-08"),
    "phorate": ("I.A.39 / I.B.4", 2, "2020-03-20"),
    "phosphamidon": ("I.A.40", 2, "2018-08-08"),
    "thiometon": ("I.A.44", 2, "2018-08-08"),
    "triazophos": ("I.A.46 / I.B.5", 2, "2020-03-20"),
    "tridemorph": ("I.A.47", 2, "2018-08-08"),
    "trichlorfon": ("I.A.49", 2, "2018-08-08"),
}
RESTRICTIONS = {
    name: (Restriction("banned", ("all",), effective, item, page),)
    for name, (item, page, effective) in _BANS.items()
}
RESTRICTIONS.update({
    "aluminium phosphide": (
        Restriction("restricted", ("approved pest-control operations",), UNSPECIFIED, "III.1", 4,
                    "use only by approved operators, except small tablets"),
        Restriction("restricted", ("15% 12 g tablet exception",), "2007-11-02", "III.1", 4),
        Restriction("restricted", ("6% tablet exception",), "2012-02-15", "III.1", 4),
        Restriction("restricted", ("tube packs of ten or twenty 3 g tablets",), "2001-07-17",
                    "III.1", 4),
    ),
    "carbofuran": (Restriction(
        "restricted", ("formulations other than 3% encapsulated granule (CG)",), "2023-10-03",
        "III.3", 4, "only the 3% encapsulated granule (CG) remains"),),
    "chlorpyrifos": (Restriction(
        "restricted", ("ber", "citrus", "tobacco"), "2023-10-03", "III.4", 4,
        "not allowed on ber, citrus or tobacco", crops=("ber", "citrus", "tobacco")),),
    "trifluralin": (Restriction(
        "restricted", ("crops other than wheat",), "2018-08-08", "III.16", 6,
        "allowed on wheat only", except_crop="wheat"),),
    "monocrotophos": (
        Restriction("restricted", ("vegetables",), "2005-10-10", "III.13", 5,
                    "banned on vegetables; 36% SL being discontinued", category="vegetables"),
        Restriction("restricted", ("new manufacturing registrations for 36% SL",), "2023-10-03",
                    "III.13 (1)–(3)", 5),
    ),
    # I.A.35 is a different paraquat salt. General paraquat and glyphosate
    # mentions carry the existing registration check, without a PPQS finding.
    "paraquat": (Restriction("check registration", (UNSPECIFIED,), UNSPECIFIED, UNSPECIFIED, 0),),
    "glyphosate": (Restriction("check registration", (UNSPECIFIED,), UNSPECIFIED, UNSPECIFIED, 0),),
})


def audit_violation(name: str, crop: str, category: str, created_on: str) -> Restriction | None:
    crop, category = crop.strip().casefold(), category.strip().casefold()
    crop = crop.split("(", 1)[0].strip()
    for rule in RESTRICTIONS.get(name, ()):
        applies = (rule.status == "banned" or crop in rule.crops
                   or (rule.category and category == rule.category)
                   or (rule.except_crop and crop not in {"", "others", rule.except_crop} and not crop.isdecimal()))
        if not applies:
            continue
        if rule.effective != UNSPECIFIED:
            try:
                if date.fromisoformat(created_on[:10]) <= date.fromisoformat(rule.effective):
                    continue
            except (ValueError, TypeError):
                continue
        return rule
    return None


def status(name: str) -> str:
    """Official status on the 31.03.2024 PPQS list: 'banned', 'restricted: ...' or 'check'."""
    rule = next(iter(RESTRICTIONS.get(name, ())), None)
    if rule and rule.status == "restricted":
        return "restricted: " + rule.note
    return "banned" if rule and rule.status == "banned" else "check"


def pesticides_to_check(text: str) -> list[str]:
    """Names of listed molecules that the text mentions, in any covered script."""
    return [name for name, p in _PATTERNS.items() if p.search(text)]


_RATE_PATTERNS = {
    "profenofos": re.compile(r"profenofos|curacron|प्रोफेनोफोस|પ્રોફેનો(?:ફોસ|ફૉસ)|ప్రోఫెనోఫా", re.I),
    "cartap hydrochloride": re.compile(r"\bcartap(?: hydrochloride)?\b|कार्टाप|કાર્ટાપ|కార్టాప్", re.I),
}


def pesticide_mentions(text: str):
    """Yield canonical molecule names and offsets for the audit."""
    return sorted((m.start(), m.end(), name)
                  for patterns in (_PATTERNS, _RATE_PATTERNS)
                  for name, pattern in patterns.items() for m in pattern.finditer(text))
