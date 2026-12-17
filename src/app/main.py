"""Kisan Smriti: find the expert answer a farmer needs, whatever language it was written in."""

from __future__ import annotations

import sys
from pathlib import Path

import html as _html
import os

# Interactive use: fail within seconds if the embedding service is down.
os.environ.setdefault("PARAM_RETRIES", "3")
os.environ.setdefault("PARAM_DEADLINE", "30")  # a user waits at most ~30 s, then gets a clear message
os.environ.setdefault("PARAM_TIMEOUT", "20")
import streamlit as st
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "app"))

from kisan_smriti import embed  # noqa: E402
from kisan_smriti.audit import AUDIT_SUMMARY, FLAGS  # noqa: E402
from kisan_smriti.data import SCRIPT_NAMES  # noqa: E402
from kisan_smriti.engine import Engine  # noqa: E402
from kisan_smriti.crops import named_crop  # noqa: E402
from kisan_smriti.data import drop_excluded  # noqa: E402

st.set_page_config(page_title="Kisan Smriti · किसान स्मृति", page_icon="🌾", layout="wide",
                   initial_sidebar_state="collapsed")

from presets import PRESETS  # noqa: E402

MAX_CHARS = 500  # longer text is cut: a farming question rarely needs more, and it keeps calls fast

from style import CSS  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading 67,000 past expert answers… (only the first time)")
def engine() -> Engine:
    return Engine(ROOT / "data" / "index")


import re as _re
from datetime import date as _date

# Molecules a reviewer asked us to flag for checking. We do not assert their legal status:
# the notice only asks the reader to confirm current registration before repeating advice.
from kisan_smriti.safety import pesticides_to_check, status as pest_status  # noqa: E402
from kisan_smriti.data import live_request  # noqa: E402
from kisan_smriti.script_convert import LANG_NAME, convert, script_of  # noqa: E402
from kisan_smriti.warnings_i18n import note as note_in  # noqa: E402


def _esc(text) -> str:
    """Record text is untrusted: escape it before any HTML rendering."""
    return _html.escape(str(text))


def match_badge(score: float) -> str:
    # Two bands from the calibration questions: at or above "high_match" the top result had the
    # right crop and query type at least 45% of the time; below it, treat results as related only.
    high = eng.settings.get("high_match")
    cut = eng.settings.get("abstain_below")
    if high is not None and score >= high:
        return "<span class='ks-badge ks-good'>Close match</span>"
    if cut is None or score >= cut:
        return "<span class='ks-badge ks-maybe'>Related · check fit</span>"
    return "<span class='ks-badge ks-weak'>Weak match</span>"


def _record_checks(r) -> tuple[int | None, list[str], list[tuple[str, str]], list[str]]:
    """(age in years if 5 or more, banned, restricted (name, detail), check-first) for one record."""
    year = str(r.get("CreatedOn", ""))[:4]
    age = _date.today().year - int(year) if year.isdigit() else None
    chems = pesticides_to_check(r["KccAns"])
    banned = [c for c in chems if pest_status(c) == "banned"]
    restricted = [(c, pest_status(c)[12:]) for c in chems if pest_status(c).startswith("restricted")]
    other = [c for c in chems if pest_status(c) == "check"]
    return (age if age is not None and age >= 5 else None), banned, restricted, other


def local_notes(r, reader: str | None) -> list[str]:
    """The same checks as pre-written sentences in the reader's language (empty if none exist)."""
    age, banned, restricted, other = _record_checks(r)
    out = [note_in("old", reader, n=age)] if age else []
    if banned:
        out.append(note_in("banned", reader, chem=", ".join(banned)))
    if restricted:
        out.append(note_in("restricted", reader, chem=", ".join(c for c, _ in restricted)))
    if other:
        out.append(note_in("check", reader, chem=", ".join(other)))
    return [x for x in out if x]


def record_notes(r, reader: str | None = None) -> list[tuple[str, str]]:
    """Age and official pesticide notes for every record shown, in the reader's language first."""
    age, banned, restricted, other = _record_checks(r)
    out = []
    if age:
        out.append(("info", "old", f"This answer is {age} years old. Check it still applies today.",
                    note_in("old", reader, n=age)))
    if banned:
        out.append(("error", "banned", f"**Banned.** Mentions **{', '.join(banned)}**, which is **banned in India** "
                                       "(PPQS list, 31 Mar 2024). Do not use or advise it.",
                    note_in("banned", reader, chem=", ".join(banned))))
    if restricted:
        detail = "; ".join(f"{c} ({d})" for c, d in restricted)
        out.append(("warning", "restricted", f"**Restricted.** Mentions **{detail}**: allowed only for limited use "
                                             "(PPQS list, 31 Mar 2024).",
                    note_in("restricted", reader, chem=", ".join(c for c, _ in restricted))))
    if other:
        out.append(("warning", "check", f"**Check first.** Mentions **{', '.join(other)}**: check it is still "
                                        "registered for this crop before using it.",
                    note_in("check", reader, chem=", ".join(other))))
    return [(kind, f"**{_md(local)}**\n\n{english}" if local else english) for kind, _, english, local in out]


def _md(text: str) -> str:
    """Pre-written note text is safe, but keep Markdown from reading its punctuation as markup."""
    return text.replace("*", "\\*").replace("_", "\\_")


def show_note(kind: str, text: str) -> None:
    {"error": st.error, "warning": st.warning}.get(kind, st.info)(text)


# Script -> BCP-47 language for the browser's own speech voice (Devanagari read as Hindi).
SPEECH_LANG = {"Telu": "te-IN", "Taml": "ta-IN", "Knda": "kn-IN", "Gujr": "gu-IN", "Guru": "pa-IN",
               "Beng": "bn-IN", "Orya": "or-IN", "Mlym": "ml-IN", "Deva": "hi-IN", "Arab": "ur-IN",
               "Latn": "en-IN"}


def read_aloud(text: str, script: str, key: str) -> None:
    """A speaker button that uses the browser's built-in speech (Web Speech API).

    Not a model call by this app: no request leaves the app, the visitor's browser or device
    speaks the text with whatever voice it has installed for that language.
    """
    import json
    import streamlit.components.v1 as components

    lang = SPEECH_LANG.get(script, "en-IN")
    name = {"te-IN": "Telugu", "ta-IN": "Tamil", "kn-IN": "Kannada", "gu-IN": "Gujarati", "pa-IN": "Punjabi",
            "bn-IN": "Bengali", "or-IN": "Odia", "ml-IN": "Malayalam", "hi-IN": "Hindi", "ur-IN": "Urdu",
            "en-IN": "English"}[lang]
    payload = json.dumps({"text": text, "lang": lang, "name": name}).replace("</", "<\\/")
    components.html(f"""
<div style="font-family:system-ui,sans-serif;display:flex;align-items:center;gap:.6rem;flex-wrap:wrap">
  <button id="b" style="font:inherit;font-size:.95rem;padding:.45rem 1rem;border-radius:99rem;border:1px solid #1B48E8;
    background:#fff;color:#1B48E8;cursor:pointer">🔊 Read aloud</button>
  <span id="n" style="font-size:.8rem;color:#555"></span>
</div>
<script>
const d = {payload};
const synth = window.speechSynthesis, b = document.getElementById("b"), n = document.getElementById("n");
function voice() {{
  const vs = synth ? synth.getVoices() : [];
  return vs.find(v => v.lang.toLowerCase() === d.lang.toLowerCase())
      || vs.find(v => v.lang.toLowerCase().startsWith(d.lang.slice(0, 2)));
}}
function note() {{
  if (!synth) {{ n.textContent = "This browser cannot read aloud."; b.disabled = true; return; }}
  if (synth.getVoices().length && !voice())
    n.textContent = "No " + d.name + " voice on this device: add one in your phone or computer speech settings.";
  else n.textContent = "";
}}
if (synth) {{ synth.onvoiceschanged = note; }}
note();
b.onclick = () => {{
  if (!synth) return;
  if (synth.speaking) {{ synth.cancel(); b.textContent = "🔊 Read aloud"; return; }}
  const u = new SpeechSynthesisUtterance(d.text);
  u.lang = d.lang; const v = voice(); if (v) u.voice = v; u.rate = 0.9;
  u.onend = u.onerror = () => {{ b.textContent = "🔊 Read aloud"; }};
  b.textContent = "⏹ Stop"; synth.speak(u);
}};
</script>""", height=48)


TODO_WORDS = {"Telu": " · ఏమి చేయాలి", "Deva": " · क्या करें", "Taml": " · என்ன செய்ய வேண்டும்",
              "Knda": " · ಏನು ಮಾಡಬೇಕು", "Gujr": " · શું કરવું", "Guru": " · ਕੀ ਕਰਨਾ ਹੈ", "Beng": " · কী করবেন",
              "Orya": " · କଣ କରିବେ", "Mlym": " · എന്ത് ചെയ്യണം"}


def for_reader(text: str, reader_script: str | None) -> tuple[str, str, str | None]:
    """(text to show, its script, the original if it was rewritten into the reader's letters). No model."""
    if not reader_script:
        return text, script_of(text), None
    shown, src = convert(text, reader_script)
    if shown == text:
        return text, src, None
    return shown, reader_script, text


def what_to_do(hits, reader_script: str) -> None:
    """Lead with the top expert answer, shown in the reader's own language and letters."""
    r = hits[0].row
    shown, shown_script, original = for_reader(str(r["KccAns"]), reader_script)
    place = ", ".join(x for x in (str(r.get("DistrictName") or "").title(), str(r.get("StateName") or "").title()) if x)
    st.markdown(
        f"<div class='ks-todo'><div class='ks-todo-h'>What to do{_esc(TODO_WORDS.get(reader_script, ''))}</div>"
        f"<div class='ks-answer'>{_esc(shown)}</div>"
        f"<div class='ks-todo-src'>KCC expert answer · {_esc(r.get('Crop'))} · {_esc(place)} · "
        f"{_esc(str(r.get('CreatedOn', ''))[:10])}</div></div>",
        unsafe_allow_html=True)
    read_aloud(" ".join([shown, *local_notes(r, reader_script)]), shown_script, key=f"todo-{r['rid']}")
    if original is not None:
        with st.expander(f"Show the original {LANG_NAME.get(script_of(original), '')} answer"):
            st.markdown(f"<div class='ks-answer'>{_esc(original)}</div>", unsafe_allow_html=True)
    for kind, text in record_notes(r, reader_script):
        show_note(kind, text)
    if reader_script in LANG_NAME and r["ans_script"] != reader_script:
        twin = eng.in_script(r["rid"], reader_script)
        if twin is not None:
            tr = twin[0]
            lang = LANG_NAME[reader_script]
            with st.expander(f"A {lang} KCC expert answered a very similar question"):
                st.caption(f"A separate real {lang} answer found by Param 2 Embedding: same crop and topic, "
                           "very close in meaning. Its advice may differ, so compare before using it.")
                st.markdown(f"<div class='ks-answer'>{_esc(tr['KccAns'])}</div>", unsafe_allow_html=True)
                read_aloud(" ".join([str(tr["KccAns"]), *local_notes(tr, reader_script)]), tr["ans_script"],
                           key=f"twin-{tr['rid']}")
                for kind, text in record_notes(tr, reader_script):
                    show_note(kind, text)


def card(hit, i: int, reader_script: str | None = None) -> None:
    r = hit.row
    shown, shown_script, original = for_reader(str(r["KccAns"]), reader_script)
    with st.container(border=True, key=f"card-{r['rid']}-{i}"):
        st.markdown(
            f"<div class='ks-card-head'><div class='ks-idx'>{i if i < 100 else i - 100:02d}</div>"
            f"<div class='ks-asked'><b>Farmer asked</b>{_esc(r['QueryText'])}</div>{match_badge(hit.score)}</div>"
            f"<div class='ks-answer'>{_esc(shown)}</div>",
            unsafe_allow_html=True)
        read_aloud(" ".join([shown, *local_notes(r, reader_script)]), shown_script, key=f"say-{r['rid']}-{i}")
        if original is not None:
            with st.expander(f"Show the original {LANG_NAME.get(r['ans_script'], '')} answer"):
                st.markdown(f"<div class='ks-answer'>{_esc(original)}</div>", unsafe_allow_html=True)
        if len(r["KccAns"]) < 40:
            st.caption("This past answer is very short.")
        for kind, text in record_notes(r, reader_script):
            show_note(kind, text)
        if reader_script and r["ans_script"] != reader_script:
            twin = eng.in_script(r["rid"], reader_script)
            if twin is not None:
                tr, ts = twin
                with st.expander(f"A {LANG_NAME.get(reader_script, reader_script)} expert's answer to a very similar question"):
                    st.caption("A separate real record found by Param 2 Embedding, very close in meaning. "
                               "Its advice may differ, so compare before using it.")
                    st.markdown(f"**{_esc(tr['QueryText'])}**")
                    st.markdown(f"<div class='ks-answer'>{_esc(tr['KccAns'])}</div>", unsafe_allow_html=True)
                    for kind, text in record_notes(tr, reader_script):
                        show_note(kind, text)
        season = r.get("Season") if r.get("Season") not in ("", "NA", "0", None) else ""
        place = ", ".join(x for x in (r.get("DistrictName", "").title() if r.get("DistrictName") else "",
                                      str(r.get("StateName") or "").title()) if x)
        meta = [("Crop", r.get("Crop")), ("Place", place), ("Season", season),
                ("Date", str(r.get("CreatedOn", ""))[:10]),
                ("Script", SCRIPT_NAMES.get(r["ans_script"], r["ans_script"])),
                ("Score", f"{hit.score:.2f}")]
        if hit.group_size > 1:
            meta.append(("Duplicates", f"{hit.group_size} merged"))
        st.markdown("<div class='ks-meta'>" + "".join(f"<span>{k} <i>{_esc(v)}</i></span>" for k, v in meta if v)
                    + "</div>", unsafe_allow_html=True)
        if st.button("More answers like this  →", key=f"mlt-{r['rid']}-{i}"):
            st.session_state["mlt"] = r["rid"]
            st.session_state["mlt_q"] = st.session_state.get("asked", "")


@st.cache_data
def load_audit(path: Path, modified_ns: int) -> tuple[pd.DataFrame, dict]:
    import json

    metadata = pq.read_metadata(path).metadata or {}
    summary = json.loads(metadata[AUDIT_SUMMARY]) if AUDIT_SUMMARY in metadata else {}
    return pd.read_parquet(path), summary


def highlighted_answer(text: str, rid: str, findings) -> str:
    spans = [(e["start"], e["end"]) for finding in findings
             for e in finding["evidence"] if e["rid"] == rid]
    merged = []
    for start, stop in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    out, start = [], 0
    for a, b in merged:
        out += [_esc(text[start:a]), f"<mark>{_esc(text[a:b])}</mark>"]
        start = b
    out.append(_esc(text[start:]))
    return "".join(out).replace("\n", "<br>")


def advice_audit(eng: Engine) -> None:
    st.markdown("#### Find past advice that should not be repeated")
    st.caption("For supervisors and trainers. Kisan Smriti checked every past answer and lists those that "
               "recommend a pesticide banned for that crop at that date, or give doses that differ a lot for "
               "the same product. Each finding shows the original text and the official source.")
    path = ROOT / "data" / "index" / "audit.parquet"
    if not path.exists():
        st.info("The advice check has not been built on this computer yet.")
        with st.expander("For the person running this app"):
            st.code("uv run python src/scripts/build_audit.py")
        return
    audit, summary = load_audit(path, path.stat().st_mtime_ns)
    if not summary:
        st.info("The advice check needs to be rebuilt on this computer.")
        with st.expander("For the person running this app"):
            st.code("uv run python src/scripts/build_audit.py")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("Answers naming a banned chemical", f"{summary['violation_answers']:,}")
    m2.metric("Groups with very different doses", f"{summary['dose_conflict_groups']:,}")
    m3.metric("Other answers to check before reuse", f"{summary['check_before_reuse_answers']:,}")
    if audit.empty:
        st.success("Nothing was flagged.")
        return
    if not audit["calibrated"].all():
        st.caption("Provisional: a person has not yet confirmed how the answers are grouped.")
    c1, c2, c3 = st.columns(3)
    crop = c1.selectbox("Crop", [""] + sorted(audit["crop"].unique()), key="audit-crop",
                        format_func=lambda x: x or "All crops")
    state = c2.selectbox("State", [""] + sorted({s for states in audit["states"] for s in states}),
                         key="audit-state", format_func=lambda x: x or "All states")
    flag = c3.selectbox("Type of problem", ["", *FLAGS], format_func=lambda f: FLAGS.get(f, "All types"),
                        key="audit-flag")
    if crop:
        audit = audit[audit["crop"] == crop]
    if state:
        audit = audit[audit["states"].map(lambda states: state in states)]
    if flag:
        audit = audit[audit["flags"].map(lambda flags: flag in flags)]
    if audit.empty:
        st.info("Nothing matches these filters. Try \"All crops\" or \"All states\".")
        return
    audit = audit.sort_values("group_id")
    by_id = {g.group_id: g for g in audit.itertuples()}
    st.caption(f"{len(by_id)} findings match.")
    selected = st.selectbox("Choose a finding", list(by_id), key="audit-group",
                            format_func=lambda rid: f"{by_id[rid].crop} · {by_id[rid].problem_label}")
    group = by_id[selected]
    if any(rid not in eng.record_positions for rid in group.record_ids):
        st.warning("This finding is out of date. The advice check needs to be rebuilt.")
        return
    st.markdown("**Why it was flagged:** " + " · ".join(FLAGS[f] for f in group.flags))
    for finding in group.findings:
        line = f"- {finding['reason']}"
        if finding["source"]:
            line += f" ([official PPQS list, item {finding['source_item']}]({finding['source']}))"
        st.markdown(line)
    members = [eng.index.records.iloc[eng.record_positions[rid]] for rid in group.record_ids]
    members.sort(key=lambda row: (row["StateName"], row["CreatedOn"], row["rid"]))
    st.markdown("**The original answers** (the flagged words are highlighted):")
    for i in range(0, len(members), 2):
        for col, record in zip(st.columns(2), members[i:i + 2]):
            with col, st.container(border=True):
                st.caption(" · ".join((record["StateName"], record["CreatedOn"][:10],
                                       SCRIPT_NAMES.get(record["ans_script"], record["ans_script"]))))
                st.markdown(f"**{_esc(record['QueryText'])}**")
                st.markdown(highlighted_answer(record["KccAns"], record["rid"], group.findings),
                            unsafe_allow_html=True)


def check_input(text: str) -> tuple[str, str | None]:
    """Return the text to search and, if it cannot be searched, a friendly reason."""
    text = " ".join(text.split())
    if not text:
        return "", "Please type a question first, or tap one of the examples."
    letters = sum(ch.isalpha() for ch in text)
    if letters < 3:
        return text, ("Please describe the problem in words, for example the crop and what you see on it: "
                      "“yellow leaves on wheat” or “गेहूं के पत्ते पीले”.")
    if len(text) > MAX_CHARS:
        return text[:MAX_CHARS], None
    return text, None


eng = engine()

import json as _hjson
import streamlit.components.v1 as components  # noqa: E402

n_records = len(eng.index.records)
with st.container(key="hero"):
    components.html((ROOT / "src" / "app" / "hero.html").read_text(encoding="utf-8")
                    .replace("{{RECORDS}}", f"{n_records:,}"), height=900, scrolling=False)

tab_search, tab_audit, tab_topics, tab_eval, tab_how = st.tabs(
    ["Ask a question", "Advice check", "What farmers ask", "Accuracy", "About"])

with tab_audit:
    advice_audit(eng)

with tab_search:
    st.markdown(
        "<div class='ks-steps'>"
        "<div class='ks-step'><span>01</span>Describe the problem: the crop and what you see</div>"
        "<div class='ks-step'><span>02</span>Press Search, in any language or script</div>"
        "<div class='ks-step'><span>03</span>Read real answers given by KCC experts</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # An example button or "Clear" fills the box on the next run, before the box is drawn
    # (Streamlit does not allow changing a widget's value after it is drawn).
    # A shared link such as ?q=गेहूं में दीमक runs that search once when the page opens.
    if "from_link" not in st.session_state:
        st.session_state["from_link"] = True
        linked = st.query_params.get("q", "").strip()
        if linked:
            st.session_state["asked"] = linked[:MAX_CHARS]
            st.session_state["q_pending"] = linked[:MAX_CHARS]
    if "q_pending" in st.session_state:
        st.session_state["q"] = st.session_state.pop("q_pending")
    if "crop_pending" in st.session_state:
        st.session_state["crop_filter"] = st.session_state.pop("crop_pending")

    with st.form("ask", clear_on_submit=False, border=True):
        typed = st.text_area(
            "Your question · आपका सवाल",
            key="q",
            height=90,
            max_chars=MAX_CHARS,
            placeholder="Example: गेहूं के पत्ते पीले हो रहे हैं · yellow leaves on wheat · "
                        "kapas me safed makhi · மிளகாயில் இலைப்பேன்",
        )
        with st.expander("Narrow the results (optional)"):
            recs = eng.index.records
            f1, f2 = st.columns(2)
            state = f1.selectbox("Only answers from this state",
                                 [""] + sorted(recs["StateName"].dropna().unique().tolist()),
                                 format_func=lambda x: x or "All states")
            crop_choices = [""] + recs["Crop"].value_counts().head(150).index.tolist()
            crop = f2.selectbox("Only answers about this crop", crop_choices, key="crop_filter",
                                format_func=lambda x: x or "All crops")
            own_first = st.checkbox("Show answers in my own script first", value=True,
                                    help="If you type in an Indian script, answers written in that script are "
                                         "shown first among the closest ones.")
        b1, b2, _ = st.columns([2, 1, 4])
        submitted = b1.form_submit_button("Search  ·  खोजें", type="primary", use_container_width=True)
        cleared = b2.form_submit_button("Clear", use_container_width=True)

    st.markdown("<div class='ks-sec'><h3>Or start from an example</h3><span>12 languages · tap to search</span></div>",
                unsafe_allow_html=True)
    with st.container(key="examples"):
        cols = st.columns(3)
        for i, (label, q, gist) in enumerate(PRESETS):
            if cols[i % 3].button(f"{label}  —  {gist}", use_container_width=True, key=f"p{i}", help=q):
                st.session_state["asked"] = q
                st.session_state["q_pending"] = q
                st.session_state.pop("mlt", None)
                st.rerun()

    if cleared:
        st.session_state.pop("asked", None)
        st.session_state.pop("mlt", None)
        st.session_state["q_pending"] = ""
        st.session_state["crop_pending"] = ""
        st.rerun()
    if submitted:
        st.session_state["asked"] = typed
        st.session_state.pop("mlt", None)

    asked = st.session_state.get("asked")
    context = (asked, state, crop, own_first)
    if st.session_state.get("problem_context") != context:
        st.session_state["problem_context"] = context
        st.session_state.pop("problem_choice", None)

    if asked is not None:
        query, problem = check_input(asked)
        if problem:
            st.info(problem)
        else:
            if len(" ".join(asked.split())) > MAX_CHARS:
                st.caption(f"Your question was long, so only the first {MAX_CHARS} characters were used.")
            try:
                with st.spinner("Searching the archive…"):
                    ans = eng.ask(query, 5, filters={"StateName": state, "Crop": crop}, prefer_script=own_first)
            except embed.OfflineMiss:
                st.warning("This app is in examples-only mode, so it can't search a new question right now. "
                           "Tap one of the examples below the search box instead.")
                st.stop()
            except RuntimeError as err:
                msg = str(err)
                if "Set PARAM_API_BASE" in msg or " 401" in msg or " 403" in msg:
                    # No key here, or the event's API access has ended: new questions can't be embedded.
                    st.warning("New questions can't be searched right now because this demo's Param 2 Embedding "
                               "access is not available. Nothing was guessed. Tap one of the 12 examples under the search box: "
                               "they use stored Param 2 results and still work.")
                else:
                    st.error("The search service didn't respond, so this question could not be searched. "
                             "Nothing was guessed. Please try again in a minute, or tap one of the examples.")
                st.stop()

            if live_request(query):
                st.warning("**Live information.** This asks for live or personal information (today's weather or prices, or your own "
                           "payment, claim or application). Past answers can't check that. Please use the live "
                           "source: IMD for weather, your mandi for prices, the PM-Kisan portal, your bank or "
                           "your insurer.")

            hits = ans.result.hits
            rt = {k: v for k, v in ans.routing.items() if not k.startswith("_")}
            if ans.result.abstained or not hits:
                st.info("**No reliable past answer was found for this question.** It may not be about farming, "
                        "or experts have not answered it before. Try naming the crop and what you see on it, "
                        "or call the Kisan Call Centre on **1800-180-1551** (free).")
            else:
                n_states = len({h.row.get("StateName") for h in hits if h.row.get("StateName")})
                n_scripts = len({h.row["ans_script"] for h in hits})
                tags = [f"<b>{n_states}</b> state{'s' if n_states != 1 else ''}"]
                if n_scripts > 1:
                    tags.append(f"<b>{n_scripts}</b> scripts")
                if rt.get("Crop"):
                    tags.append(f"Crop <b>{_esc(rt['Crop'][0])}</b>")
                if rt.get("QueryType"):
                    tags.append(f"Topic <b>{_esc(rt['QueryType'][0])}</b>")
                st.markdown(f"<div class='ks-summary'><span class='big'><em>{len(hits)}</em> past expert answers</span>"
                            + "".join(f"<span class='tag'>{t}</span>" for t in tags) + "</div>",
                            unsafe_allow_html=True)
                mentioned = named_crop(drop_excluded(query), eng.crop_aliases)
                if (mentioned and not crop and mentioned in crop_choices
                        and all(h.row["Crop"] != mentioned for h in hits[:3])):
                    st.warning(f"You mentioned **{mentioned}**, but the closest answers are about other crops.")
                    if st.button(f"Show only {mentioned} answers", key="only-crop", type="primary"):
                        st.session_state["crop_pending"] = mentioned
                        st.rerun()
                elif rt and "Crop" in rt and hits[0].row["Crop"] != rt["Crop"][0]:
                    st.warning(f"Check the crop: the first answer is about **{hits[0].row['Crop']}**, but most "
                               f"similar questions were about **{rt['Crop'][0]}**. If that's your crop, choose it "
                               "under *Narrow the results*.")
                if ans.options:
                    st.markdown("**Which of these is closest to your problem?** Tap one to see its answers first.")
                    ocols = st.columns(len(ans.options))
                    for i, option in enumerate(ans.options):
                        if ocols[i].button(option.label, key=f"problem-{i}", use_container_width=True):
                            st.session_state["problem_choice"] = i
                    choice = st.session_state.get("problem_choice")
                    if choice is not None and choice < len(ans.options):
                        hits = ans.hits_for_option(choice)
                what_to_do(hits, ans.query_script)
                st.markdown("<div class='ks-sec'><h3>All matching expert answers</h3></div>", unsafe_allow_html=True)
                st.caption("These are real answers given earlier to other farmers. Advice from another state or "
                           "season may not fit your field: check with your local agriculture officer before "
                           "buying or spraying anything.")
                for i, h in enumerate(hits, 1):
                    card(h, i, ans.query_script)

            with st.expander("Technical details"):
                st.write(f"Question script: {SCRIPT_NAMES.get(ans.query_script, ans.query_script)}")
                st.write(f"Search time: {ans.latency_ms:.0f} ms · Param 2 Embedding calls for this question: "
                         f"{ans.model_calls}" + (" (reused a saved result)" if ans.from_cache else ""))
                if rt:
                    for fld, label in (("QueryType", "Topic"), ("Crop", "Crop")):
                        if fld in rt:
                            st.write(f"{label} guess: {rt[fld][0]} ({rt[fld][1]:.0%} of the "
                                     f"{ans.routing.get('_votes', '')} closest past questions)")
                if ans.result.abstained:
                    st.write(f"Best match score {ans.result.top_score:.2f}; the app only answers when the evidence "
                             "is strong enough (threshold measured on held-out questions).")

    if st.session_state.get("mlt"):
        st.divider()
        st.markdown("<div class='ks-sec'><h3>More answers like this one</h3><span>No new model call</span></div>", unsafe_allow_html=True)
        for i, h in enumerate(eng.more_like_this(st.session_state["mlt"]).hits, 1):
            card(h, 100 + i)

with tab_topics:
    import json as _json
    tp = ROOT / "data" / "index" / "topics.json"
    if tp.exists():
        st.caption("The most common kinds of farmer questions in the archive, grouped by meaning. "
                   "Each group is named after a real past question.")
        for t in _json.loads(tp.read_text(encoding="utf-8")):
            with st.expander(f"{t['name'].strip().capitalize()}  ·  {t['size']:,} questions"):
                st.write("Crops:", ", ".join(f"{k} ({v})" for k, v in t["top_crops"].items() if k))
                st.write("Topics:", ", ".join(f"{k} ({v})" for k, v in t["top_query_types"].items() if k))
                st.write("States:", ", ".join(f"{k} ({v})" for k, v in t["top_states"].items() if k))
                st.write("Answer scripts:", ", ".join(f"{SCRIPT_NAMES.get(k, k)} ({v})" for k, v in t["scripts"].items()))
    else:
        st.info("This list has not been built yet.")

with tab_eval:
    rep = ROOT / "evaluation" / "results" / "eval.md"
    st.markdown(rep.read_text(encoding="utf-8") if rep.exists() else "Evaluation report not built yet.")

with tab_how:
    m = eng.meta
    st.markdown(
        f"""
**Who is it for?** Farmers, Kisan Call Centre advisors and agriculture extension workers. Anyone can type a
question in Hindi, Marathi, Gujarati, Punjabi, Tamil, Telugu, Bengali, Kannada, Odia, English or Hinglish.

**What does it show?** Only real answers that Kisan Call Centre experts gave before. It never writes new
advice, so it cannot make anything up. If nothing close enough exists, it says so.

**How does it understand other languages?** One AI model, **Param 2 Embedding** by BharatGen, turns each
question and answer into numbers that capture its meaning. Questions and answers that mean the same thing
get similar numbers, whatever the language or script.

**The data:** {m['rows']:,} cleaned Kisan Call Centre records ({m['dim']}-number vectors). Weather and
market-price calls are removed because those answers expire.

**One model, listed openly.** The only model call is Param 2 Embedding, made from
`src/kisan_smriti/embed.py`: once per record when the index is built, and once per new question.
Questions already seen come from a local cache. Everything else is arithmetic on those vectors.

**Please remember:** past advice can be out of date or meant for another region. Check doses and
chemicals with your local agriculture officer before using them.
"""
    )

with st.sidebar:
    st.markdown("### Tips for a good question")
    st.markdown("- Name the **crop** (wheat, cotton, tomato…)\n"
                "- Say **what you see** (yellow leaves, holes, insects, white powder…)\n"
                "- Any language or script works\n"
                "- Weather, prices and payment status need live sources, not past answers")
    st.divider()
    st.metric("Param 2 calls since the app started", embed.calls_made)
    st.caption("Model: Param 2 Embedding (BharatGen). No other model runs in this app.")
    st.caption("Data: Kisan Call Centre transcripts, Ministry of Agriculture & Farmers Welfare, "
               "via data.gov.in, under the Government Open Data License – India.")


def _cards_html() -> str:
    shown_path = ROOT / "evaluation" / "results" / "shown.json"
    native, refused = {}, None
    if shown_path.exists():
        shown = _hjson.loads(shown_path.read_text(encoding="utf-8"))
        native = shown.get("native_questions", {}).get("app_default", {})
        refused = shown.get("off_topic", {}).get("refused")
    curve = [[k, round(native[key] * 100, 1)] for k, key in ((1, "first_card"), (3, "any_of_3"), (5, "any_of_5"))
             if key in native] or [[1, 0.0], [5, 0.0]]
    return ((ROOT / "src" / "app" / "cards.html").read_text(encoding="utf-8")
            .replace("{{CURVE}}", _hjson.dumps(curve))
            .replace("{{TOP5}}", f"{curve[-1][1]:.1f}")
            .replace("{{REFUSED}}", f"{refused * 100:.1f}" if refused is not None else "most"))


with st.container(key="usecases"):
    components.html(_cards_html(), height=1500, scrolling=False)

st.markdown(
    f"<div class='ks-foot'><span>Kisan Smriti · {len(eng.index.records):,} KCC records</span>"
    "<span>Team Snack Overflow · tallamSai</span>"
    "<span>One model: Param 2 Embedding, BharatGen</span>"
    "<span>Data: data.gov.in · GODL-India</span></div>",
    unsafe_allow_html=True,
)
