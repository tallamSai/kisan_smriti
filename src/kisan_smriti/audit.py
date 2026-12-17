"""Find candidate advice conflicts from stored vectors and original records."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kisan_smriti.data import usable_mask
from kisan_smriti.rank import answer_groups
from kisan_smriti.safety import RESTRICTIONS, UNSPECIFIED, audit_violation, pesticide_mentions

FLAGS = {
    "dose": "Dose differs by more than 2×",
    "violation": "Recommendation covered by a PPQS ban",
}

AUDIT_COLUMNS = ["group_id", "crop", "problem_label", "states", "chemicals_per_state",
                 "dose_ranges", "strengths", "flags", "findings", "violation_record_ids",
                 "check_record_ids", "record_ids"]
AUDIT_SUMMARY = b"kisan_smriti.audit_summary"

_FORMULATIONS = "EC SC SP WP WG WDG SL G GR CS ZC OD FS DP DS ME EW SG CG".split()
# Component spellings let transliterated codes use spaces or punctuation, e.g. ई. सी.
_CODE_LETTERS = {
    "C": ("सी", "સી"), "D": ("डी", "ડી"), "E": ("ई", "इ", "ઈ", "ઇ"),
    "F": ("एफ", "एफ़", "એફ"), "G": ("जी", "જી"), "L": ("एल", "એલ"),
    "M": ("एम", "એમ"), "O": ("ओ", "ઓ"), "P": ("पी", "પી"),
    "R": ("आर", "આર"), "S": ("एस", "એસ"),
    "W": ("डब्ल्यू", "डबल्यू", "ડબલ્યુ", "ડબ્લ્યુ"), "Z": ("जेड", "ज़ेड", "ઝેડ", "ઝેડ્"),
}


def _code_pattern(codes: list[str]) -> str:
    return "|".join(
        f"(?P<{code}>" + r"[.\t ]*".join(
            "(?:" + "|".join((letter, *_CODE_LETTERS[letter])) + ")" for letter in code
        ) + ")"
        for code in sorted(codes, key=len, reverse=True)
    )


_NUM = r"[0-9]+(?:\.[0-9]+)?"
_END = r"(?![\w\u0900-\u0d7f])"
_HORIZONTAL = r"[^\S\r\n]"
_STRENGTH = re.compile(
    rf"(?<![0-9.])(?P<percent>{_NUM}){_HORIZONTAL}*(?P<symbol>[%％])?{_HORIZONTAL}*"
    rf"(?:{_code_pattern(_FORMULATIONS)}){_END}", re.I,
)
_AMOUNTS = {
    "ml": r"ml|millilit(?:re|er)s?|एम\s*\.?\s*एल\.?|मिली\s*लीटर|मिलि\s*लीटर|मि\.?ली\.?|मिली|मिलीलीटर|"
          r"મિલિ\s*લીટર|મિલી\s*લીટર|મિલી|મીલી|મી\.?લી\.?|ਮਿਲੀ\s*ਲੀਟਰ|ਮਿਲੀਲੀਟਰ|"
          r"மில்லி\s*லிட்டர்|மி\.?லி\.?|மில்லி|మిల్ల[ిీ]\s*లీట(?:ర్లు|రు)|మి\.?లీ\.?|మిల్ల[ిీ]|"
          r"মিলি\s*লিটার|মিলি|ಮಿಲಿ\s*ಲೀಟರ್|ಮಿಲಿ|ମିଲି\s*ଲିଟର|ମିଲି",
    "kg": r"kg|kilograms?|किलो\s*ग्राम|किलोग्राम|किलो|कि\.?ग्रा\.?|કિલો\s*ગ્રામ|કિલો|"
          r"ਕਿਲੋ\s*ਗ੍ਰਾਮ|ਕਿਲੋ|கிலோ\s*கிராம்|கிலோ|కిలో\s*గ్రాము?|కిలో|কিলোগ্রাম|কেজি|ಕಿಲೋಗ್ರಾಂ|ಕೆಜಿ|କିଲୋଗ୍ରାମ|କିଲୋ",
    "g": r"gm?s?|grams?|ग्राम|ग्रा\.?|ગ્રામ|ગ્રા\.?|ਗ੍ਰਾਮ|ਗਰਾਮ|கிராம்|கிராம்கள்|గ్రాము(?:లు)?|గ్రా|গ্রাম|ಗ್ರಾಂ|ଗ୍ରାମ",
    "l": r"l|ltr?s?|lit\.?|lit(?:re|er)s?|लीटर|लिटर|લીટર|લિટર|ਲੀਟਰ|லிட்டர்|லிட்|లీట(?:ర్లు|రు)|লিটার|ಲೀಟರ್|ଲିଟର",
}
_BASES = {
    "l": _AMOUNTS["l"],
    "acre": r"acres?|एकड़|एकड़|एकर|એકર|એકड़|ਏਕੜ|ஏக்கர்|ఎకరా(?:కు|కి)?|একর|ಎಕರೆ|ଏକର",
    "ha": r"ha|hectares?|हेक्टेयर|हेक्टर|હેક્ટર|હેક્ટેર|ਹੈਕਟੇਅਰ|ஹெக்டேர்|హెక్టారు|হেক্টর|ಹೆಕ್ಟೇರ್|ହେକ୍ଟର",
    "pump": r"pumps?|tanks?|पंप|पम्प|टंकी|टैंक|પંપ|પમ્પ|ટાંકી|ਪੰਪ|ਟੈਂਕ|"
            r"பம்ப்|டேங்க்|పంపు|పంప్|ట్యాంకు|পাম্প|ট্যাংক|ಪಂಪ್|ಟ್ಯಾಂಕ್|ପମ୍ପ|ଟାଙ୍କି",
}
_PER = r"/|per|प्रति|प्रती|प्रत्‍येक|પ્રતિ|દર|ਪ੍ਰਤੀ|ਪ੍ਰਤਿ|ਪਿੱਛੇ|பிரதி|ஒவ்வொரு|ప్రతి|প্রতি|ಪ್ರತಿ|ପ୍ରତି"
_DOSE = re.compile(
    rf"(?<![0-9.])(?P<low>{_NUM})(?:{_HORIZONTAL}*(?:[-–]|से|to){_HORIZONTAL}*(?P<high>{_NUM}))?"
    rf"{_HORIZONTAL}*(?P<measure>{'|'.join(_AMOUNTS.values())})"
    rf"(?:{_HORIZONTAL}*(?:{_PER}){_HORIZONTAL}*(?:(?P<volume>{_NUM}){_HORIZONTAL}*)?"
    rf"(?P<basis>{'|'.join(_BASES.values())})(?:க்கு|కి|కు)?)?{_END}",
    re.I,
)
# A dot inside a decimal or abbreviation such as E.C. is not a clause break.
_BREAK = re.compile(r"[;\n!?।॥+]|(?<![0-9])\.(?=\s|[0-9]|$)|(?<=[0-9])\.(?![0-9])")
_NEGATED_BEFORE = re.compile(
    r"(?:do not|don['’]t|never|avoid|instead of|ban(?:ned)?|मना|प्रतिबंधित|ન\s+કર|પ્રતિબંધિત)"
    r"(?:\s+\w+){0,6}\s*$", re.I,
)
_NEGATED_AFTER = re.compile(
    r"^\s*(?:(?:is|was)\s+(?:banned|prohibited)|(?:का)?\s*प्रयोग\s*न|વાપરશો\s*નહીં)", re.I,
)
_ADVICE = re.compile(
    r"\b(?:spray|use|apply|mix|recommend(?:ed)?|application|treat(?:ment)?)\b|"
    r"छि[ड़ड़]क|फवार|प्रयोग|उपयोग|इस्तेमाल|मिलाकर|छांट|છંટકાવ|સ્પ્રે|ઉપયોગ|વાપર|ભેળવી|"
    r"ਛਿੜਕ|ਸਪਰੇਅ|ਵਰਤ|தெளி|பயன்படு|పిచికా|చల్ల|వేయ|వాడ|"
    r"স্প্রে|ছিটা|ব্যবহার|ಸಿಂಪಡ|ಬಳಸಿ|ସିଞ୍ଚନ|ସ୍ପ୍ରେ",
    re.I,
)
_LEADING_BASIS = re.compile(
    rf"(?:{_PER.removeprefix('/|')}){_HORIZONTAL}*(?:(?P<volume>{_NUM}){_HORIZONTAL}*)?"
    rf"(?P<basis>{'|'.join(_BASES.values())}){_HORIZONTAL}*$", re.I,
)
# A quantity followed by "water" is the spray volume, not an application rate.
_WATER_AFTER = re.compile(
    r"^[^\S\r\n]*(?:of[^\S\r\n]+|में[^\S\r\n]+)?(?:water|पानी|जल|पाणी|પાણી|ਪਾਣੀ|நீர்|தண்ணீர்|నీట|నీరు|জল|ನೀರ|ପାଣି)",
    re.I,
)
_FORM_LINK = re.compile(r"[\W_]*(?:dichloride[\W_]*)?", re.I)


@dataclass(frozen=True)
class Strength:
    start: int
    end: int
    chemical: str
    percent: float
    formulation: str


@dataclass(frozen=True)
class Dose:
    start: int
    end: int
    chemical: str
    unit: str
    low: float
    high: float
    strength: tuple[float, str] | None


def _normal_unit(text: str, names: dict[str, str]) -> str:
    return next(unit for unit, spellings in names.items() if re.fullmatch(spellings, text, re.I))


def _dose_value(match: re.Match, leading: re.Match | None) -> tuple[str, float, float]:
    measure = _normal_unit(match["measure"], _AMOUNTS)
    context = match if match["basis"] else leading
    basis = _normal_unit(context["basis"], _BASES) if context else ""
    low, high = sorted((float(match["low"]), float(match["high"] or match["low"])))
    factor = 1000 if measure in {"kg", "l"} else 1
    measure = {"kg": "g", "l": "ml"}.get(measure, measure)
    if basis == "ha":
        basis, factor = "acre", factor * 0.4047
    quantity = float(context["volume"] or 1) if context else 1
    factor = factor / quantity if quantity > 0 else 0
    return (f"{measure}/{basis}" if basis else measure), low * factor, high * factor


def answer_evidence(text: str):
    """Read strengths and rates with offsets into the original, full answer."""
    mentions = pesticide_mentions(text)
    normal = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)

    def chemical_before(start: int, *, for_strength: bool = False) -> str:
        preceding = next(((end, name) for _, end, name in reversed(mentions) if end <= start), None)
        if preceding is None:
            return ""
        end, name = preceding
        if for_strength:
            # Some multilingual matchers identify the stem of a pesticide name.
            while end < start and unicodedata.category(normal[end])[0] in "LM":
                end += 1
            if not _FORM_LINK.fullmatch(normal[end:start]):
                return ""
        return name if not _BREAK.search(normal[end:start]) else ""

    strengths = []
    for match in _STRENGTH.finditer(normal):
        formulation = next(code for code in _FORMULATIONS if match[code])
        if formulation == "G" and match["symbol"] is None:
            continue  # A bare "400 g" is a mass.
        strengths.append(Strength(match.start(), match.end(), chemical_before(match.start(), for_strength=True),
                                  float(match["percent"]), formulation))
    doses = []
    previous_end = 0
    for match in _DOSE.finditer(normal):
        if any(s.start <= match.start() < s.end for s in strengths):
            continue
        if _WATER_AFTER.match(normal[match.end():]):
            continue
        name = chemical_before(match.start())
        strength = next((s for s in reversed(strengths) if s.end <= match.start()), None)
        if strength and _BREAK.search(normal[strength.end:match.start()]):
            strength = None
        if strength and (strength.start < previous_end or strength.chemical != name):
            # Do not borrow the previous application's strength for a water
            # volume, fertiliser quantity or another product in a list.
            name, strength = "", None
        leading = _LEADING_BASIS.search(normal[previous_end:match.start()]) if not match["basis"] else None
        unit, low, high = _dose_value(match, leading)
        doses.append(Dose(match.start(), match.end(), name, unit, low, high,
                          (strength.percent, strength.formulation) if strength else None))
        previous_end = match.end()
    return mentions, strengths, doses


def _crop_groups(vectors: np.ndarray, threshold: float, top_k: int, batch: int):
    """Greedy groups, bounded by the seed's top-k and a pairwise similarity floor."""
    assigned = np.zeros(len(vectors), dtype=bool)
    for start in range(0, len(vectors), batch):
        seeds = np.arange(start, min(start + batch, len(vectors)))
        seeds = seeds[~assigned[seeds]]
        if not len(seeds):
            continue
        scores = vectors[seeds] @ vectors.T
        for seed, sim in zip(seeds, scores):
            if assigned[seed]:
                continue
            assigned[seed] = True
            eligible = np.flatnonzero((sim >= threshold) & ~assigned)
            nearest = eligible[np.argsort(-sim[eligible], kind="stable")[:top_k]]
            group = [seed]
            for i in nearest:
                if np.all(vectors[group] @ vectors[i] >= threshold):
                    group.append(i)
                    assigned[i] = True
            yield group


def build_groups(records: pd.DataFrame, vectors: np.ndarray, threshold: float,
                 top_k: int = 12, batch: int = 128, dup_threshold: float = 0.95,
                 exclusions: dict | None = None):
    if vectors.ndim != 2 or len(records) != len(vectors):
        raise ValueError("Record and vector counts differ")
    if not 0 < threshold <= 1 or top_k < 1 or batch < 1:
        raise ValueError("Invalid audit grouping settings")
    norms = np.linalg.norm(vectors.astype(np.float32), axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Index contains non-finite or zero vectors")
    records = records.reset_index(drop=True)
    crops = records["Crop"].fillna("").astype(str).str.strip()
    numeric = crops.str.isdecimal()
    if exclusions is not None:
        exclusions.update(numeric_crop_records_excluded=int(numeric.sum()), numeric_crop_groups_excluded=0)
    clean = records[usable_mask(records["KccAns"]) & crops.ne("")]
    for crop, rows in clean.groupby("Crop", sort=True):
        if str(crop).strip().isdecimal() and exclusions is None:
            continue
        rows = rows.sort_values("rid")
        docs = vectors[rows.index].astype(np.float32) / norms[rows.index, None]
        if str(crop).strip().isdecimal():
            exclusions["numeric_crop_groups_excluded"] += sum(
                1 for _ in _crop_groups(docs, threshold, top_k, batch)
            )
            continue
        canonical = answer_groups(rows["KccAns"].tolist())
        rows = rows.to_dict("records")
        for group in _crop_groups(docs, threshold, top_k, batch):
            members = [rows[i] for i in group]
            v = docs[group]
            central = int((v @ v.mean(axis=0)).argmax())
            yield inspect_group(crop, members, central, v, canonical[group], dup_threshold)


def _excerpt(row: dict, start: int, end: int) -> dict:
    text = row["KccAns"]
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", start)
    return dict(rid=row["rid"], start=start, end=end, excerpt=text[left:right if right >= 0 else len(text)])


def _status_findings(row: dict, crop: str, mentions: list, doses: list[Dose]) -> list[dict]:
    findings = []
    seen = set()
    text = row["KccAns"]
    for start, end, name in mentions:
        if name in seen or (name == "methyl parathion" and text[start:end].casefold() == "parathion"):
            continue
        clause_prefix = _BREAK.split(text[:start])[-1]
        clause_suffix = _BREAK.split(text[end:], maxsplit=1)[0]
        if _NEGATED_BEFORE.search(clause_prefix) or _NEGATED_AFTER.match(clause_suffix):
            continue
        if not (_ADVICE.search(clause_prefix + " " + clause_suffix)
                or any(d.chemical == name and end <= d.start
                       and not _BREAK.search(text[end:d.start]) for d in doses)
                or text.strip().casefold() == text[start:end].casefold()):
            continue
        rule = audit_violation(name, crop, row.get("Category") or "", row.get("CreatedOn") or "")
        if rule is None:
            continue
        scope = ("all uses" if rule.scope == ("all",) else
                 rule.category if rule.category else ", ".join(rule.scope))
        when = (f" · applies after {rule.effective}" if rule.effective != UNSPECIFIED
                else " · effective date unspecified in PPQS")
        findings.append(dict(
            flag="violation", chemical=name, reason=f"{name} · {scope}{when}",
            source=rule.source, source_item=rule.item, evidence=[_excerpt(row, start, end)],
        ))
        seen.add(name)
    return findings


def _distinct_evidence(members, parsed, violations, vectors, canonical, threshold):
    """Keep different dose evidence even when wording and record vectors are similar."""
    fingerprints = [
        (frozenset(name for _, _, name in mentions),
         frozenset((s.chemical, s.percent, s.formulation) for s in strengths),
         frozenset((d.chemical, d.unit, d.low, d.high, d.strength) for d in doses))
        for mentions, strengths, doses in parsed
    ]
    reps = []
    for i in sorted(range(len(members)), key=lambda i: (-bool(violations[i]), i)):
        if any(fingerprints[i] == fingerprints[j] and (canonical[i] == canonical[j] or (
            vectors is not None and vectors[i] @ vectors[j] >= threshold
        )) for j in reps):
            continue
        reps.append(i)
    return reps


def inspect_group(crop: str, members: list[dict], central: int, vectors: np.ndarray | None = None,
                  canonical: np.ndarray | None = None, dup_threshold: float = 0.95) -> dict:
    if canonical is None:
        canonical = answer_groups([row["KccAns"] for row in members])
    parsed = [answer_evidence(row["KccAns"]) for row in members]
    violations = [_status_findings(row, crop, mentions, doses)
                  for row, (mentions, _, doses) in zip(members, parsed)]
    reps = _distinct_evidence(members, parsed, violations, vectors, canonical, dup_threshold)
    by_state = defaultdict(set)
    observations = defaultdict(list)
    violation_rids, check_rids, strengths, findings = [], [], [], []
    for i, row in enumerate(members):
        mentions, forms, doses = parsed[i]
        names = {name for _, _, name in mentions}
        by_state[row["StateName"] or ""].update(names)
        if i not in reps:
            continue
        if violations[i]:
            violation_rids.append(row["rid"])
            findings.extend(violations[i])
        elif names.intersection(RESTRICTIONS):
            check_rids.append(row["rid"])
        for s in forms:
            strengths.append(dict(rid=row["rid"], chemical=s.chemical, percent=s.percent,
                                  formulation=s.formulation, text=row["KccAns"][s.start:s.end]))
        for d in doses:
            if d.chemical and d.strength is not None and "/" in d.unit and d.low > 0:
                observations[d.chemical, d.strength, d.unit].append((d, row))

    ranges = []
    for (name, (percent, formulation), unit), rates in sorted(observations.items()):
        low = min(d.low for d, _ in rates)
        high = max(d.high for d, _ in rates)
        pairs = [(left, right) for left in rates for right in rates
                 if left[1]["rid"] != right[1]["rid"] and right[0].low > 2 * left[0].high]
        ranges.append(dict(chemical=name, percent=percent, formulation=formulation, unit=unit,
                           low=low, high=high, conflict=bool(pairs)))
        if pairs:
            (a, left), (b, right) = max(pairs, key=lambda pair: pair[1][0].low / pair[0][0].high)
            findings.append(dict(
                flag="dose", chemical=name,
                reason=f"{name} {percent:g}% {formulation} · {a.high:g} vs {b.low:g} {unit}",
                source="", source_item="",
                evidence=[_excerpt(left, a.start, a.end), _excerpt(right, b.start, b.end)],
            ))
    flags = [flag for flag, found in (
        ("dose", any(r["conflict"] for r in ranges)), ("violation", violation_rids),
    ) if found]
    return dict(group_id=min(row["rid"] for row in members), crop=crop,
                problem_label=members[central]["QueryText"],
                states=sorted(s for s in by_state if s),
                chemicals_per_state=[dict(state=s, chemicals=sorted(by_state[s]))
                                     for s in sorted(by_state) if by_state[s]],
                dose_ranges=ranges, strengths=strengths, flags=flags, findings=findings,
                violation_record_ids=sorted(violation_rids), check_record_ids=sorted(check_rids),
                record_ids=[r["rid"] for r in members])
