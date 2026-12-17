# Kisan Smriti

**Team Snack Overflow** · Author: **tallamSai** ([github.com/tallamSai](https://github.com/tallamSai)) · BharatGen Embeddathon 2026

**Kisan Smriti helps Kisan Call Centre advisors find past answers across Indian languages and helps supervisors review conflicting advice.**

**A real example.** The Telugu question **పత్తిలో గులాబీ రంగు పురుగు** (pink bollworm in cotton) retrieves Gujarati KCC records from Gujarat, including Bhavnagar and Amreli. [Recorded results](evaluation/results/cross_script_example.json)

<!-- headline-results:start -->
**69.1%** of held-out real questions had a matching card in the first five · **72.5%** first-card accuracy on native-script questions · **98.9%** of off-topic questions refused. [Product results](evaluation/results/shown.json)
<!-- headline-results:end -->

**What is new**

- **Advice audit** flags conflicting application rates and recommendations covered by a PPQS ban. It shows the copied evidence and the source for each ban finding.
- **Cross-script search** uses Param 2 Embedding and crop aliases. When several groups of records are close, the advisor can choose a problem using the original questions.
- **No reliable past answer** appears when similarity or support from distinct records is too low.

Run it with `uv run streamlit run src/app/main.py` after putting the event API key in `.env` (see [Try it](#try-it)). Without a key, set `OFFLINE=1` for the stored examples, or run Param 2 locally.

---

Tested on 9 Indian languages, English, romanised Hindi and Hinglish.

**Why it is different:** India's Kisan Call Centre (KCC) archive already holds expert answers to most farmer problems, but each answer is locked in the language and script it was logged in. Kisan Smriti is a search tool for the KCC advisor on the call. The advisor finds what colleagues in other states already answered, in any script, and sees:
- where and when each answer was given;
- a warning when it names a pesticide whose registration must be checked;
- the closest record in their own script;
- a plain "no reliable past answer" when the archive has nothing close.

There is no chatbot and no generated text. One model, **Param 2 Embedding**, does all the work.

Built by **Team Snack Overflow** (author: tallamSai) for the BharatGen Embeddathon 2026 (Techfest, IIT Bombay). *Smriti* means "memory": the app recalls answers experts already gave; it does not write new ones.

![Kisan Smriti home screen: "Every farming answer, in every Indian language", with an Ask a question button, a picture of the match flow from a Hindi question to a Punjabi expert answer, and the 11 supported scripts.](extra/screenshot_home.png)

![Kisan Smriti results for the Telugu question పత్తిలో గులాబీ రంగు పురుగు (pink bollworm in cotton): 5 past expert answers from Gujarat, written in Gujarati, with a "Which of these is closest to your problem?" choice. Answer 1 names chlorpyrifos and carries the official note: restricted use (PPQS list, 31 Mar 2024). Answer 2 carries a "6 years old, check it still applies" note.](extra/screenshot_search.png)

## Results at a glance

The table reports held-out retrieval results. The off-topic set influenced earlier support-check design, as noted under Limits. [Full evaluation](evaluation/results/eval.md) · [Product outputs](evaluation/outputs/)

| | Kisan Smriti (Param 2) | best keyword search |
|---|---|---|
| Real farmer questions (139, held out): at least one matching answer in the top 5 | **71.2%** | 52.5% |
| Real farmer questions: share of the top 5 that match | **44.3%** | 32.8% (gain +11.5 points, 95% CI +7.2 to +16.1) |
| Questions written in 8 Indian languages (80, labels fixed before the first run): share of the top 5 that match | **46.8%** | 35.5% (gain +11.3, CI +2.0 to +20.5) |
| Held-out answers in 8 scripts used as questions (353) | **30.0%** | 26.2% (gain +3.9, CI +1.1 to +6.4) |
| Off-topic questions refused (91, in 10 scripts) | **98.9%** (95% CI 94.0–100%) | n/a |

*Matching* means the result has the same crop and the same query type that KCC staff gave the question's own record: a proxy, not an agronomist's judgement (see Limits).

## Try it

**0. With the event API key (how we run it):**

```bash
uv sync
cp .env.example .env       # then put your key after PARAM_API_KEY= and the event URL after PARAM_API_BASE=
uv run streamlit run src/app/main.py
```

On Windows PowerShell use `Copy-Item .env.example .env`. Open http://localhost:8501. `.env` is listed in `.gitignore` and is never committed; `.env.example` holds the variable names only. Each new question makes one Param 2 Embedding call; repeated questions come from the local cache.

**Using the app.** Type a question in any language (the crop and what you see, for example "गेहूं के पत्ते पीले" or "kapas me safed makhi") and press **Search · खोजें**, or tap one of the 12 examples. A link such as `http://localhost:8501/?q=गेहूं में दीमक` opens with that search already run. "Narrow the results" filters by state or crop. When the closest answers are about a different crop from the one you named, a one-tap button shows only that crop. Live questions (today's price or weather, your own PM-Kisan payment) get a pointer to the live source. Questions that are off-topic or too vague get "no reliable past answer" instead of a guess.

**1. Type any question (Param 2 runs on your computer; no GPU or API key):**

```bash
uv sync --extra local
PARAM_BACKEND=local uv run streamlit run src/app/main.py
```

On Windows PowerShell: `uv sync --extra local`, then `$env:PARAM_BACKEND="local"; uv run streamlit run src/app/main.py`.

This loads BharatGen's open Param 2 Embedding weights ([`bharatgenai/Param2-Embedding-1.4B`](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B)). The event pages call the model "Param 2 Embedding"; this is its published open-weights release, and its vectors match the event API's at cosine similarity 0.9996 or more on our checks. They need a free Hugging Face account that has accepted the model's access terms (`hf auth login`); the first download is about 3 GB.
- **Same model as the event API:** on 32 test texts, the local vectors had cosine ≥ 0.9996 with the API's.
- **Speed on a laptop CPU:** the first question takes 20–40 s while the model loads, then about 1.5 s per question.

**2. Examples only (no download):**

```bash
uv sync
OFFLINE=1 uv run streamlit run src/app/main.py
```

The 12 example buttons, the index (67,474 records) and the full evaluation run from Param 2 vectors stored in `data/index/`. In this mode a newly typed question gets a clear message and is never guessed. With pip instead of uv: `pip install -r requirements.txt` (add `torch transformers` for option 1, and `-r requirements-dev.txt` for the evaluation and tests).

**3. A Param 2 server instead** (BharatGen's Docker image, from its launch blog; needs a GPU; we have not run this path ourselves):

```bash
docker run --gpus all -p 8000:8000 --entrypoint param2-embedding-serve \
  bharatgenai/vllm-openai-param2-embedding:v0.35.0 \
  --model bharatgenai/Param2-Embedding-1.4B --max-model-len 2048 --trust-remote-code
PARAM_API_BASE=http://localhost:8000/v1 PARAM_API_KEY=local uv run streamlit run src/app/main.py
```

## Why this matters beyond the hackathon

Tags: **[V]** checked on the source, **[A]** reported by one source, **[L]** our own measurement.

- **The advisory gap is human.** India has about one public extension worker for 1,156 farm holdings, against norms of 1:400 to 1:1,000 ([ICAR, Indian Farming](https://epubs.icar.org.in/index.php/IndFarm/article/download/86718/35479/221914); [Down To Earth](https://www.downtoearth.org.in/science-technology/50-000-dedicated-scientists-still-agriculture-is-an-orphan-of-science-59570)) **[A]**. Each advisor's time is the scarce resource.
- **The knowledge already exists.** The Kisan Call Centre archive holds about 34–40 million answered calls since 2006 ([ICAR KCC-CHAKSHU](https://kcc-chakshu.icar.gov.in/); [KisanQRS](https://arxiv.org/abs/2411.08883)) **[A]**, published as open data ([data.gov.in](https://www.data.gov.in/)) **[V]**. In our 67,474-record slice, 28.3% of records repeat another record's exact answer, and 92% of held-out real questions find a past answer that clears our measured threshold **[L]**. The problem is finding it across scripts, which is what Param 2 does.
- **The market is moving to AI advisory.** Digital Green's Farmer.Chat (a generative assistant) reports over 460,000 farmers reached, with Cisco Foundation support ([Cisco](https://www.clinicalleader.com/doc/cisco-investing-in-ai-digital-innovation-for-india-s-farming-future-0001)) and Rockefeller Foundation backing for a national scale-up in India ([Rockefeller](https://www.rockefellerfoundation.org/grantee-impact-stories/how-an-ai-based-app-is-bridging-the-information-gap-for-indias-farmers/)), and is linked to the government's VISTAAR advisory infrastructure **[A]**. Indian-language AI is attracting capital: Sarvam AI announced a $234M first close of a $300M Series B at a $1.5B valuation ([Sarvam](https://www.sarvam.ai/announcing-series-b)) **[V]**.
- **Our wedge, and why it is different:** generative assistants write new text, which can invent a dose. Kisan Smriti only retrieves answers that trained KCC advisors already gave, with state, date, original script and an official pesticide status. That makes it a grounding layer that any advisory product (KCC desks, KVKs, VISTAAR-style apps, chat assistants) can sit on, and it runs on one sovereign Indian model.
- **What it shows about embedding models (for BharatGen):** multilingual retrievers are known to prefer answers in the question's own language ([LAReQA](https://arxiv.org/abs/2004.05484)) **[V]**, and cross-lingual retrieval in Indian languages is still hard ([PI-Indic-Align](https://arxiv.org/abs/2601.10205)) **[A]**. On real KCC data, Param 2 beats keyword search on cross-script matching (Indian-script questions matched only against English-script records: 21.0% vs 15.2%) **[L]**, and our per-script table below shows exactly where it is still weak (Tamil, Bengali, Gurmukhi answers): a concrete, reproducible test bed for the next Param 2 release.
- **What we have not shown yet:** no advisor has used it on live calls, and relevance is graded by labels, not yet by agronomists. Those are the next steps (see Limits).

## Who it is for

A **Kisan Call Centre advisor or KVK extension worker** taking a call. The farmer describes a problem in Gujarati, Punjabi, Tamil or Hinglish. The advisor types it as heard and, in about a second, sees how colleagues across India have answered the same problem before. That includes answers logged in another state's script, which keyword search cannot match.

**What it is not:** it does not diagnose a crop, write advice, or replace the advisor's judgement. It finds evidence: what trained KCC advisors answered before, where and when, so the advisor can decide faster.

## What it does

1. **Search across scripts:** 67,474 KCC records from 34 states and 342 crops, answered in English, Hindi, Marathi, Tamil, Gujarati, Telugu, Punjabi and Bengali.
2. **Trust signals on every answer:**
   - the raw similarity, labelled "close match" at or above 0.84 (on calibration questions, the top result there had the right crop and query type at least 45% of the time) and "related: check it fits" below that. Matches across scripts score lower, so most cross-script results carry the second label: the advisor checks that the record fits the exact problem. Similarity measures meaning, not correctness;
   - **"Show answers written in my script first"** (on by default) gives priority to cards in the question's Indian script among the 15 closest. Latin-script questions skip script priority. The crop and pesticide checks still apply. The ordering variants are measured in `evaluation/results/shown.json` (written by `evaluation/export_outputs.py`). Script-first was judged on the native test questions because there is no native-script calibration set. Treat its gain as optimistic;
   - **crop check:** when the first card names a different crop from most of the close past calls (the "Likely crop" vote), the closest answer about the voted crop moves to the top and the rest keep their order. Chosen on calibration data only (`evaluation/ordering_calibration.py`, results in `evaluation/results/ordering_calibration.json`: real-question calibration part first card 47.5% → 50.8%; held-out answers dev split 30.7% → 32.9%). Caveat: the crop check favours the crop label that the proxy metric also checks, so part of the gain may be the metric rewarding its own label, then measured on test (see "What the app actually shows"). If no close answer names the voted crop, a warning asks the advisor to confirm the crop;
   - **corrections:** "not termite, it is yellow rust" (also "... nahi, ... hai" and "... नहीं, ... है"; English and Hindi patterns only) sends only the corrected problem to Param 2;
   - **live or personal requests** ("will it rain in the next two hours", "has my PM-Kisan payment been credited") get a notice that past answers cannot check live weather, prices or a farmer's own account, and a pointer to the live source;
   - **answers naming a pesticide banned in India are demoted within the default ordering.** An explicit crop or chosen problem takes precedence. Every flagged card still carries the warning;
   - a note when the answer is five or more years old;
   - a pesticide note with the **official status** from the Plant Protection Directorate's list of banned and restricted pesticides. Search shows a banned, restricted, or confirm-registration note based on chemical mentions. The same age and pesticide notes appear on every record shown, including the same-script record under a result. [PPQS, updated 31 Mar 2024](https://ppqs.gov.in/sites/default/files/list_of_pesticides_which_are_banned_refused_registration_and_restricted_in_use_0.pdf#page=1)
   - a note when the original answer is brief.
3. **Records never shown or counted** (`hidden_at_load` in `src/kisan_smriti/data.py`, applied the same way in the app and the evaluation): 697 records whose text was destroyed by an encoding error in the source ("??? ??" in place of Hindi or Gujarati letters), records with personal details (e.g. Kannada PM-Kisan applicant names), and answers that are only a hidden phone number.
4. **The "no reliable answer" support check counts distinct answers, not copies:** KCC logs the same answer many times (28.3% of records repeat another record's exact answer), so six copies of one answer count as one. Letters, digits and Indian vowel signs are kept when comparing (कल and काल stay different); near-identical templates that differ only in a reference number still count separately, a known gap.
5. **"No reliable past answer"** in either of two cases:
   - the best match is below a similarity cut-off;
   - fewer than 6 distinct answers clear that cut-off. A real farming question has many close past records; an off-topic question that resembles one or two has few.

   Both settings are chosen on calibration questions only.
6. **Route to:** a vote of the closest past calls suggests the query type and the likely crop. Only records that clear the cut-off vote, at least 3 of them; otherwise no route is suggested. It stays inside the state and crop filters.
7. **Every answer in the reader's language, with no translation model:**
   - **What to do:** the top expert answer leads the results in a highlighted box headed in the reader's language.
   - **In your letters:** an answer written in another Indian script is shown in the reader's own letters. Indian scripts share one Unicode layout, so `src/kisan_smriti/script_convert.py` rewrites Gujarati as Telugu (or any pair, or as English letters) with fixed tables. A fixed list swaps common farm words (spray, water, seed, crop, fertiliser, control, days, and) into the reader's language. Chemical names, doses and units carry over unchanged. It is labelled "the original answer, written in your letters", and the original is one tap away. It is not a translation: the remaining words stay in the original language.
   - **A real answer in your language:** Param 2 Embedding finds the closest record whose answer was written in the reader's own script, only with the same crop and query type and a similarity of at least 0.90. We checked lower cut-offs: at 0.85, matches were often different advice for the same crop (another chemical or dose), so they are not shown as equivalent. It is labelled as a separate answer to compare.
   - **Read aloud:** a speaker button on every answer uses the browser's built-in speech voice for the reader's language (Hindi, Telugu, Tamil, …). The app makes no call for it; if the device has no voice for that language, the button says so.
8. **What farmers ask:** a map of 40 topics in the archive, each named by the real record at its centre.
9. **Crop names and problem choices.** A single detected crop moves its cards ahead of cards for other crops. The dictionary combines archive word counts with a curated name list. When two or three groups have enough close matches and their leading scores are close, **Which problem is it?** shows copied call summaries and a click puts that group's cards first.
10. **Advice audit.** Filter by crop, state or finding. The tab shows full original answers, state, date, script and the copied lines behind each finding. Groups use stored vectors and a same-crop similarity floor. Dose comparisons require distinct answers with the same chemical, stated formulation strength and application basis. Ban findings use the record's crop, category and date and link to the applicable PPQS item.

It **never writes new text.** Everything shown is a real KCC record. Phone numbers, email addresses and personal scheme-status records are removed or masked; public toll-free helplines (1800…) are kept.

## Languages tested

**Questions:** Hindi, Marathi, Punjabi, Gujarati, Tamil, Telugu, Bengali, Kannada, Odia, English, romanised Hindi and Hinglish (mixed Hindi-English).

**Answers in the index:** English, Hindi (and other Devanagari), Tamil, Gujarati, Telugu, Punjabi and Bengali, plus 76 Kannada records. The archive's Odia answers (43) and most Kannada answers (84) are held out as test questions, so Odia and Kannada questions are answered from records in other scripts.

## Model calls (every one)

| where | when | what is sent | model |
|---|---|---|---|
| `src/kisan_smriti/embed.py` → `POST /v1/embeddings` | once per indexed record, when the index is built: `src/scripts/build_index.py`, `grow_index.py`, `refresh_documents.py`, or `snapshot_index.py` from cache | the record's call summary + crop + answer | Param 2 Embedding (`param2-embedding`, 1,024 dimensions) |
| `src/kisan_smriti/embed.py` → `POST /v1/embeddings` | once per evaluation or example question, at build time: `src/scripts/build_index.py`, `build_question_set.py`, `export_query_cache.py`, `refresh_documents.py`, and `evaluation/run.py` for any question not yet stored | the question, with `instruction: "Retrieve text based on user query."` | Param 2 Embedding |
| `src/kisan_smriti/embed.py` → `POST /v1/embeddings` | once per new question typed in the app (none for the examples or in `OFFLINE=1` mode) | the question, with the same `instruction` field | Param 2 Embedding |
| `src/kisan_smriti/embed.py` → `local_param2.py` (only with `PARAM_BACKEND=local`) | instead of the API, for any of the above | the same text and `instruction`, through the official weights' own `encode` method | Param 2 Embedding (`bharatgenai/Param2-Embedding-1.4B`, on this machine) |
| `src/kisan_smriti/embed.py` → `POST /v1/embeddings` | once per record, for one experiment only (rejected, not in the product): `src/scripts/embed_summaries.py` | the record's call summary + crop | Param 2 Embedding |
| `evaluation/run.py`, `evaluation/export_outputs.py`, `evaluation/make_blind_set.py`, `evaluation/summary_view.py`, `src/scripts/snapshot_grown.py`, `apply_filters.py`, `build_topics.py` | evaluation and index upkeep | nothing: stored vectors only (`OFFLINE=1`) | none |
| `src/scripts/build_audit.py`, Advice audit tab, `evaluation/audit_check.py` | build, view and review the advice audit | nothing | none |
| `crops.py`, problem choices, `evaluation/search_calibration.py` | ordering and calibration from archive text and stored vectors | nothing new | none |
| `src/kisan_smriti/script_convert.py` and `warnings_i18n.py` ("in your language") | every answer and safety note shown to a reader | nothing: fixed Unicode letter tables, a fixed farm-word list and hand-written safety sentences in 9 languages | none |
| "Read aloud" button (`read_aloud` in `src/app/main.py`) | when the visitor presses it | nothing from the app: the visitor's own browser speaks the shown text with its built-in Web Speech API voice | none called by the app |

Param 2 Embedding is the sole model. TF-IDF and BM25 are keyword matching. Baselines run only in the evaluation, never in the app.
- Script detection is a Unicode-range lookup.
- Candidate retrieval uses the dot product of the question vector with every record vector.
- Grouping, routing, topics and "read it in your script" are arithmetic on the same stored vectors.

`tests/test_no_other_models.py` fails the build in three cases:
- any file in `src/` or `evaluation/` other than `local_param2.py` imports a model library;
- any file other than `embed.py` imports an HTTP client;
- `local_param2.py`, the one file allowed to import `torch` and `transformers`, loads any model id other than `bharatgenai/Param2-Embedding-1.4B`.

## How it works

```
KCC records ──clean (rules)──▶ Param 2 (documents) ──▶ vectors on disk
question ──▶ Param 2 (query + instruction field) ──▶ dot product with every record
        ──▶ cut-off + support check ──▶ group near-identical answers (cosine ≥ 0.95) ──▶ results
```

- **Data:** a balanced sample of 67,474 cleaned records from the KCC archive. Every record in the thinner scripts was included first: Telugu, Punjabi, Bengali, Gujarati, Kannada and Tamil.
- **Cleaning (rules only):**
  - drop weather and market-price calls, because their answers expire;
  - drop personal scheme-status records (instalment, registration and OTP messages), weather forecasts, contact-only or mostly-contact answers, and answers under 25 characters;
  - remove exact duplicates, and show records with the same answer text once;
  - mask phone numbers and emails;
  - remove the Tamil "கேள்வி … பதில்" (question … answer) prefix and keep only the answer. With the prefix, those records matched unrelated questions.
- **Search:** dot product of L2-normalised vectors, as the model card specifies. Questions carry the task instruction in the API's `instruction` field, as BharatGen's launch blog recommends; documents carry none. Against pasting the instruction into the text, we measured no significant difference.
- **Record text:** summary, crop and answer, cut at 800 characters. 315 of 67,474 records are longer; the median is 155 characters.
- **Safeguards:**
  - record text is HTML-escaped;
  - the app refuses an index whose vectors are missing, mismatched or non-finite;
  - an advisor waits at most 30 s for the API, then gets a clear error.

## How well it works

- **Evaluation code:** [`evaluation/run.py`](evaluation/run.py), run as `python -m evaluation.run`. It uses stored vectors, so it needs no model call.
- **Product outputs:** [`evaluation/export_outputs.py`](evaluation/export_outputs.py) writes, for every test question, what the full product path returned (`evaluation/outputs/*.csv`).
- **Experiment log:** [`evaluation/experiments.md`](evaluation/experiments.md) lists every change we tried, with its measurement, including the ones we rejected.

<!-- product-results:start -->
**What the app shows.** A match uses the stored crop and query-type labels. Right after one click is the share of all questions with a matching group among the options. The last column counts only prompts that displayed options.

| Split | First card, before → current | Hit@3, before → current | Hit@5, before → current | Options shown | Right after one click | Right when shown |
|---|---:|---:|---:|---:|---:|---:|
| Calibration (199) | 38.2% → 38.7% | 44.7% → 44.7% | 49.2% → 49.2% | 10.6% | 8.0% | 76.2% |
| Real questions (139) | 52.5% → 53.2% | 61.9% → 64.0% | 68.3% → 69.1% | 21.6% | 17.3% | 80.0% |
| Native-script questions (80) | 60.0% → 72.5% | 76.2% → 85.0% | 78.8% → 87.5% | 23.8% | 22.5% | 94.7% |
| Answers used as queries (353) | 31.2% → 33.1% | 44.8% → 47.0% | 50.1% → 50.4% | 4.2% | 2.3% | 53.3% |

Search calibration uses the real-question and answer-query development splits. The options metric uses the same crop and query-type proxy as first-card accuracy.

The crop dictionary uses a minimum of 12 archive questions and a 90% crop association ratio. Problem choices use 0.9 cosine similarity and a 0.02 leading-score margin. [Calibration results](evaluation/results/search_calibration.json)

**Advice audit.** 178 flagged groups include 2 with dose conflicts and 176 with a PPQS ban finding. After collapsing duplicate evidence, 188 answers were flagged for a ban and 2,130 other answers were marked check before reuse. Numeric crop codes excluded 584 source records and 499 otherwise eligible groups. The 0.9 cosine threshold is provisional pending grouping review. Human conflict precision on 40 sampled flagged groups is **not yet checked**. [Audit results](evaluation/results/audit.json)
<!-- product-results:end -->

**Advice audit review.** Mark each row in the [grouping sample](evaluation/audit_calibration_0_9.csv) `same problem` or `different problems`. Rebuild the audit after grading. The threshold requires 27 of 30 groups marked `same problem` before it can be accepted. Mark the separate [conflict sample](evaluation/audit_conflicts.csv) `real conflict` or `not a conflict`, then run `uv run python -m evaluation.audit_check --grading` followed by `uv run python -m evaluation.update_readme`.

Rebuild the audit with `uv run python src/scripts/build_audit.py`. Run `uv run python -m evaluation.audit_check` to export the conflict sample. A percentage followed by a formulation code is recorded as product strength. Rates per litre, per pump and per area use separate bases. Different ingredients can be equally valid depending on local conditions. The audit uses text patterns, so mentions in warnings and unclear recommendations still need human review. Check current registration before reusing historical advice.

**Test sets:**
- **Real questions:** 198 held-out KCC call summaries, phrased the way questions arrive (all in Latin script). The first 59 were available for calibration, including the two "no reliable answer" settings. The other 139 are the test set. Questions that match an indexed summary after ignoring case, punctuation and the "asked about" lead-in were removed.
- **Native-script questions:** 80 questions we wrote, 10 each in Hindi, Marathi, Gujarati, Punjabi, Tamil, Telugu, Bengali and Kannada, with crop and query-type labels committed before the first run (`evaluation/native_questions.csv`).
- **Indian-script answers as queries:** 353 held-out answers in 8 scripts. Answers whose text also appears in the index (ignoring case and punctuation) were removed.
- **Stress sets, written by us:** 15 romanised, 15 code-mixed, 10 hard-negative and 91 off-topic questions.

**1. Real questions** (139):

| | at least one match in top 5 | share of top 5 that match | MRR@10 |
|---|---|---|---|
| **Kisan Smriti (Param 2)** | **71.2%** (63.3–78.4) | **44.3%** (38.0–51.1) | **0.572** |
| Keyword search (character n-gram TF-IDF) | 52.5% | 32.8% | 0.427 |
| Keyword search (BM25) | 47.5% | 27.1% | 0.360 |

**2. Native-script questions** (80): share of the top 5 that match, Param 2 against TF-IDF.

| Hindi | Marathi | Gujarati | Punjabi | Tamil | Telugu | Bengali | Kannada | **all** |
|---|---|---|---|---|---|---|---|---|
| **58** / 56 | **58** / 30 | **68** / 60 | 36 / **54** | **34** / 18 | **36** / 28 | **48** / 38 | **36** / 0 | **46.8** / 35.5 |

At least one match in the top 5: 70.0% against 66.3%, a difference that is not significant. Per language, 10 questions each: only the overall gain is significant.

**3. Held-out answers used as questions** (353, in 8 scripts, against 67,474 records):

| script | Param 2 | TF-IDF | | script | Param 2 | TF-IDF |
|---|---|---|---|---|---|---|
| Devanagari | **40.4%** | 31.8% | | Odia | **37.2%** | 20.9% |
| Gurmukhi | 25.5% | **26.0%** | | Kannada | **35.3%** | 33.2% |
| Telugu | 25.3% | **35.8%** | | Gujarati | **29.0%** | 18.8% |
| Bengali | 21.4% | **24.5%** | | Tamil | 18.6% | **20.5%** |
| **all** | **30.0%** | 26.2% | | random | 3.0% | |

**Other results** (Param 2 vs the best keyword search):
- **Param 2 with the refusal check, before display ordering:**
  - 92.1% of real test questions get an answer (the rest get "no reliable answer");
  - the top result has matching labels for 50.0% of those;
  - "Route to" names the right query type for **76%** of real questions (CI 69–83%). The same vote over keyword-search neighbours gets 64%, and always guessing the most common type gets 42%;
  - it names the right crop for **80%** (CI 73–87%), against 68% and 24%.
- **Only English records allowed:** for Indian-script answers used as questions, 21.0% against 15.2%.
- **Same crop, different problem:** 56% against 36%.
- **Romanised questions:** 51% against 40%.
- **Mixed Hindi-English:** 71% against 68%.

**Measured but not used:**
- **Neighbour-label boost:** it raises label match, but lowers real-question hit@5 (71.2% → 66.2%), and it rewards the same labels the metric checks. It stays off.
- **Rocchio feedback, script centring, CSLS hub penalty:** each was flat or worse on hit@5.
- **Smaller vectors:** 512 dimensions cost 0.7 points and 256 cost 1.7. 1,024 is kept.

## Limits and known failures (read before trusting it)

- **Who wrote the questions:** all 139 real questions are KCC call summaries in Latin script. The 80 native-script questions were written by us, not by farmers. Fresh questions from advisors and farmers are the next test.
- **"No reliable answer" counts distinct answers, not independent sources:** near-identical templates (same text, different reference number) can still together pass the support check.
- **Corrections:** an explicit correction ("Mustard, not aphid, it is white rust", "गेहूं में दीमक नहीं, पीला रतुआ है") is handled by cutting the excluded problem before embedding (`drop_excluded` in `src/kisan_smriti/data.py`). On 12 correction questions we wrote (`evaluation/corrections.csv`, run with `evaluation/check_corrections.py`; 5 crops, both directions), the first card named the right problem for all 10 English and the Hindi one; the romanised Hindi one got "no reliable answer". Other negations ("not germinating") are left as typed, and free-form negation is not understood.
- **The archive is old:** almost all records are from 2023 or earlier (7 from 2024 in our slice). The app marks answers five or more years old; doses and scheme rules must be checked against current guidance.
- **Local applicability:** many answers come from another state. The card shows the state; set the State filter when local practice matters.
- **No agronomist grading or advisor study yet.** "Match" is the crop + query-type proxy. Time saved and workflow fit are hypotheses, not results. A blind grading kit is ready in `evaluation/make_blind_set.py` and `evaluation/score_blind.py`.
- **Similar is not identical.** A close match can describe a different cause, and local conditions (state, season, variety, soil) change the right advice. The advisor must judge whether it applies. Old answers can be out of date, which is why the age and pesticide notes exist.
- **Weak spots we found:**
  - **Telugu, Bengali, Tamil and Punjabi answer-queries:** Param 2 is below character TF-IDF on these (Punjabi by 0.5 points). Several native Telugu questions also returned other crops.
  - **Telugu crop names:** a Telugu chilli-thrips question returned tamarind and turmeric records in the earlier search. The dictionary now recognises forms of `మిరప`, while crop priority still depends on eligible chilli records being retrieved.
  - **Romanised crop names:** the earlier search often missed "gehu" and "gehun" while the same question in Devanagari worked. Both spellings now trigger wheat priority when the question names a single recognised crop.
  - **Example choice:** the 12 example buttons were chosen to show the product; these failures are why some first drafts were replaced.
- **Off-topic refusals are not perfect:** "weather of london today" was still answered. The off-topic set also shaped the support check (`evaluation/experiments.md`, rows 7–8), so it is not a fully clean test.
- **Exact problem:** the label match checks crop and query type, and "Plant Protection" covers every pest and disease, so a label "match" can be a different pest on the same crop. The 12 example buttons all show the exact problem first, but that is by choice: the Marathi, Telugu, Punjabi, Tamil and Kannada examples were replaced by native-script test questions after the first drafts missed the exact pest (the earlier Punjabi wheat yellow-rust and Tamil paddy stem-borer questions returned stem borer and neck blast first). Paddy blast in Telugu and Tamil, and Bengali potato late blight, are known misses.
- **Punjabi:** on our native-script questions, keyword search beats Param 2 (54% against 36%).
- **Privacy masking is rule-based.** Names inside free text could remain. A real deployment needs a data-protection review.
- **Small stress sets,** written by us.

## Related work

- **KCC search has been done before.** KisanQRS (Rehman and Kumar, 2023, [IIT Indore repository](https://dspace.iiti.ac.in/handle/123456789/12713)) used similarity, clustering and an LSTM on a subset of 34M KCC calls. Kisan Smriti does not claim to be the first. What it adds: cross-script matching with one multilingual model, no training, advisor-facing trust signals, and a published paired evaluation.
- **BharatGen's own agri assistant** ([Krishi Sathi](https://arxiv.org/abs/2508.03719)) used a 12B instruction model for crop and intent, plus a separate English embedding model. Kisan Smriti does both jobs with Param 2 alone.
- **BharatGen's launch demo SETU** answers citizen questions from articles. Kisan Smriti is a narrower tool for one user, the KCC advisor.

## Repository layout

```
README.md            this file
.env.example         PARAM_API_KEY= and PARAM_API_BASE= (names only)
requirements.txt     pip dependencies (uv users: pyproject.toml + uv.lock)
src/kisan_smriti/     search engine, crop aliases and advice audit
src/app/             Streamlit app (main.py), example questions, page style (style.py)
                     and the two interactive sections (hero.html, cards.html; HTML/CSS/JS, no model)
.streamlit/          Streamlit theme
src/scripts/         index building, cleaning and offline audit building
evaluation/          test questions, calibration, audit review samples, outputs, results and experiments
data/index/          records, stored Param 2 vectors, cached questions, crop aliases and audit
extra/               screenshots (home, search results) and slides (Kisan_Smriti.pptx)
tests/               model-rule guard and safeguard tests (pytest)
```

## Rebuild everything

The historical index build below needs the original embedding setup. The supplied index supports the evaluation, crop dictionary and advice audit without re-embedding the records.

```bash
cp .env.example .env          # add PARAM_API_KEY and PARAM_API_BASE
curl -L -o data/raw/kcc.parquet --create-dirs \
  https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts/resolve/main/data/train-00000-of-00001.parquet
uv run python src/scripts/build_index.py --n-latin 3000 --n-native 2000 --eval-per-script 100
uv run python src/scripts/build_question_set.py
uv run python src/scripts/grow_index.py       # adds records, thinnest scripts first
uv run python src/scripts/snapshot_grown.py
uv run python src/scripts/apply_filters.py    # cleaning rules; no model call
uv run python src/scripts/refresh_documents.py
uv run python src/scripts/apply_filters.py
uv run python -m evaluation.run
uv run python src/scripts/build_topics.py
uv run python src/scripts/export_query_cache.py
uv run python evaluation/export_outputs.py
uv run python src/scripts/build_audit.py
uv run python -m evaluation.audit_check
uv run python -m evaluation.update_readme
uv run pytest -q
```

## Team

- **Team:** Snack Overflow
- **Author:** tallamSai ([github.com/tallamSai](https://github.com/tallamSai))
- **Repository:** [github.com/tallamSai/kisan_smriti](https://github.com/tallamSai/kisan_smriti)

## Credits and licences

- **Data:** Kisan Call Centre query data, Ministry of Agriculture & Farmers Welfare, from the Open Government Data Platform India ([data.gov.in](https://data.gov.in)) under the [Government Open Data License – India](https://data.gov.in/government-open-data-license-india). We read it through the Hugging Face copy [`Omegaindebt/Kisan_Call_Centre_Transcripts`](https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts); the GODL terms of the original government release govern its use. **Data files in `data/index/` remain under GODL-India, not MIT.**
- **Model:** [Param 2 Embedding](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B) by BharatGen (Apache 2.0, per the launch blog), through the event API and, after it, the official open weights.
- **Libraries:** NumPy, pandas, PyArrow, httpx, python-dotenv and Streamlit. PyTorch and Transformers run Param 2 locally. Scikit-learn, SciPy and rank-bm25 support evaluation.
- **Code:** MIT (see `LICENSE`), © tallamSai / Team Snack Overflow. Built with AI coding assistance, which the event rules allow; the product itself runs only Param 2 Embedding.
