## How well it works

*Kisan Smriti · Team Snack Overflow · author: tallamSai*

**Test set:** 353 held-out Kisan Call Centre answers written in Indian scripts (neither the records nor their answer text are in the index), searched against 67,474 indexed records. A result is relevant when it has the same crop **and** the same query type as the query's own record, as labelled by KCC staff. Square brackets: 95% bootstrap confidence interval.

| method | label match @5 | hit @5 | MRR @10 |
|---|---|---|---|
| Random | 0.030 [0.022–0.039] | 0.136 [0.102–0.170] | 0.072 [0.052–0.093] |
| Char n-gram TF-IDF | 0.262 [0.225–0.295] | 0.516 [0.462–0.569] | 0.416 [0.374–0.463] |
| BM25 (words) | 0.254 [0.220–0.290] | 0.496 [0.442–0.552] | 0.394 [0.349–0.443] |
| Param 2 (1024 dims) | 0.300 [0.265–0.337] | 0.538 [0.482–0.589] | 0.432 [0.387–0.479] |
| Param 2 (512 dims) | 0.293 [0.259–0.331] | 0.516 [0.462–0.564] | 0.423 [0.377–0.472] |
| Param 2 (256 dims) | 0.282 [0.247–0.320] | 0.507 [0.456–0.561] | 0.418 [0.374–0.463] |
| Param 2 + script centering | 0.303 [0.267–0.341] | 0.527 [0.473–0.575] | 0.408 [0.363–0.453] |
| Param 2 + CSLS hub penalty | 0.254 [0.221–0.287] | 0.518 [0.467–0.572] | 0.388 [0.348–0.435] |
| Param 2 + feedback (Rocchio) | 0.315 [0.276–0.349] | 0.533 [0.482–0.584] | 0.429 [0.384–0.475] |
| Param 2 + feedback + CSLS | 0.299 [0.266–0.337] | 0.521 [0.467–0.575] | 0.419 [0.375–0.470] |
| Param 2 + neighbour-label boost (lambda=0.1, set on dev) | 0.346 [0.305–0.390] | 0.496 [0.439–0.547] | 0.440 [0.391–0.490] |

**Paired difference in label match @5 (same test questions, 95% bootstrap CI; an interval above 0 means a real gain):**

| comparison | difference |
|---|---|
| Param 2 minus char n-gram TF-IDF | +0.039 [+0.011 to +0.064] |
| Param 2 minus BM25 | +0.046 [+0.020 to +0.073] |
| Neighbour-label boost minus plain Param 2 | +0.046 [+0.028 to +0.063] |
| Rocchio feedback minus plain Param 2 | +0.015 [+0.006 to +0.025] |

**Real questions:** 139 call summaries of held-out records (how questions are actually phrased; all in Latin script), same relevance rule.

| method | label match @5 | hit @5 | MRR @10 |
|---|---|---|---|
| Char n-gram TF-IDF | 0.328 [0.263–0.394] | 0.525 [0.439–0.604] | 0.427 [0.350–0.502] |
| BM25 (words) | 0.271 [0.212–0.328] | 0.475 [0.388–0.554] | 0.360 [0.292–0.434] |
| Param 2 (1024 dims) | 0.443 [0.380–0.511] | 0.712 [0.633–0.784] | 0.572 [0.499–0.646] |
| Param 2 + neighbour-label boost (disclosed, off in product) | 0.517 [0.440–0.588] | 0.662 [0.590–0.741] | 0.570 [0.487–0.653] |

Param 2 minus TF-IDF on these questions: +0.115 [+0.072 to +0.161].

Instruction sent as the API's `instruction` field minus instruction pasted into the text: +0.014 [-0.006 to +0.035]; mean cosine between the two query vectors 0.984 (below 1, so the server does use the field).

**Cross-script only:** the same Indian-script questions searched against the English/romanised records alone, so a match cannot come from sharing the question's script.

| method | label match @5 | hit @5 | MRR @10 |
|---|---|---|---|
| Char n-gram TF-IDF | 0.152 [0.124–0.184] | 0.312 [0.261–0.365] | 0.253 [0.215–0.294] |
| BM25 (words) | 0.141 [0.113–0.169] | 0.272 [0.224–0.314] | 0.231 [0.193–0.272] |
| Param 2 (1024 dims) | 0.210 [0.176–0.243] | 0.394 [0.343–0.445] | 0.305 [0.266–0.349] |
| Param 2 + neighbour-label boost (lambda=0.1, set on dev) | 0.270 [0.229–0.314] | 0.408 [0.360–0.456] | 0.342 [0.296–0.388] |

**By script (label match @5, test split):**

| script | queries | Param 2 | char TF-IDF |
|---|---|---|---|
| Kannada | 59 | 0.353 | 0.332 |
| Devanagari (Hindi, Marathi…) | 56 | 0.404 | 0.318 |
| Gujarati | 49 | 0.290 | 0.188 |
| Bengali-Assamese | 44 | 0.214 | 0.245 |
| Odia | 43 | 0.372 | 0.209 |
| Tamil | 43 | 0.186 | 0.205 |
| Gurmukhi (Punjabi) | 40 | 0.255 | 0.260 |
| Telugu | 19 | 0.253 | 0.358 |

**Routing a call (test split):** accuracy of predicting the query's own label by a weighted vote of its 15 nearest records.

| label | always guess the most common | Param 2 neighbours | char TF-IDF neighbours |
|---|---|---|---|
| QueryType | 0.314 | 0.694 | 0.683 |
| Crop | 0.201 | 0.552 | 0.513 |

**Saying "no reliable answer" (dev split):** raising the threshold trades coverage for precision.

| threshold | questions answered | top-1 precision |
|---|---|---|
| 0.672 | 100% | 0.350 |
| 0.756 | 90% | 0.333 |
| 0.790 | 80% | 0.348 |
| 0.809 | 70% | 0.378 |
| 0.824 | 60% | 0.393 |
| 0.831 | 50% | 0.443 |
| 0.844 | 40% | 0.482 |
| 0.858 | 30% | 0.500 |
| 0.871 | 20% | 0.536 |
| 0.892 | 10% | 0.500 |

**Stress tests (questions written by our team, labels set by us before running):**

| set | questions | Param 2 label match @5 | char TF-IDF |
|---|---|---|---|
| romanised | 15 | 0.507 | 0.400 |
| code mixed | 15 | 0.707 | 0.680 |
| hard negative | 10 | 0.560 | 0.360 |

Out-of-domain questions (passport, cricket, recipes…): 99% of 91 correctly get "no reliable answer" at the threshold 0.695 (set so 98% of real dev questions are answered); 98% of the farming stress questions are still answered.

**Where it fails (random sample of wrong top results, test split):**

- *2மீ x 2 மீட்டர் (வரிசைக்கு வரிசை இரண்டு மீட்டர் செடிக்குச்செடி 1.5 மீட்டர்) ஏக்கருக்கு 400 கிராம் விதை* (Pumpkin / Field Preparation) → ASKING ABOUT THE SEED RATE FOR SEED BED. (Paddy (Dhan)). আপনি এক কাঠা জায়গার বীজতলার জন্য বীজ ফেলুন ২.৫-৪ কেজি । (Paddy (Dhan) / Seeds, score 0.771)
- *தொடர்புக்கு திருவள்ளூர் மாவட்டம் கால்நடை பல்கலைக்கழக பயிற்சி மற்றும் ஆராய்ச்சி நிலையம் தொலைபேசி 044-25551579* (POULTRY FARM / Livestock Products Processing and Packaging) → Asking about villupuram Veterinary University Training and Research Centre contact number (Bovine(Cow,Buffalo)). தொடர்பு எண் 04146 - 225244 (Bovine(Cow,Buffalo) / Animal Production (Piggery, Goatery, Sheep Farming etc.), score 0.858)
- *ਬੀ ਟੀ ਨਰਮੇ ਦੀਆਂ ਹਲਕੇ ਤੋਂ ਦਰਮਿਆਨੀ ਜਮੀਨ ਲਈ ਸਿਫਾਰਸ਼ ਕਿਸਮਾਂ ਹਨ - ਰਾਸੀ 650,ਰਾਸੀ 776,ਰਾਸੀ 653,ਰਾਸੀ 926,ਸ਼੍ਰੀਰਾਮ -6588-2,ਅੰਕੁਰ -3028,ਅੰਕੁਰ -555,ਯੂ ਐਸ -51,ਯੂ ਐਸ -91,ਬਾਏ* (Cotton (Kapas) / Varieties) → Information regarding recommended varieties of BT cotton? (Others). ਬੀ ਟੀ ਨਰਮੇ ਦੀਆਂ ਸਿਫਾਰਸ਼ ਕਿਸਮਾਂ ਹਨ - ਪੀ ਏ ਯੂ ਬੀ ਟੀ 1 , ਰਾਸੀ 650,ਰਾਸੀ 773,ਰਾਸੀ 776,ਅੰਕੁਰ -3228 (Others / Varieties, score 0.861)
- *நடவு செய்து 90 வது நாளில் அறுவடை செய்ய வேண்டும்.* (Onion / Cultural Practices) → Asking about velimasal harvest information. முதல் அறுவடை விதைத்த 90 நாட்களிலும் , அடுத்தடுத்த அறுவடை 50 நாட்களுக்கு ஒருமுறை அறுவடை செய்யவும் (velimasal / Cultural Practices, score 0.817)
- *ଧାନ ରେ ମୂଳ ସାର ହିସାବ ରେ Urea @ 4 kg, DAP @ 35 kg and MOP @ 15 kg ଏକର ପିଛା ପ୍ରୟୋଗ କରନ୍ତୁ. ଏହାର ୨୧ ଦିନ ପରେ ପିଲ ସାର ରେ Urea @ 20 kg, Zinc sulphate @ 10 kg କିମ୍ବା M* (Paddy (Dhan) / Fertilizer Use and Availability) → Fertilizer dose in Paddy (Paddy (Dhan)). Recommended to apply Urea @ 4 kg, DAP @ 35 kg, MOP @ 15 kg per acre in paddy as basal dose fertilizer application Recom (Paddy (Dhan) / Nutrient Management, score 0.876)

Limits: crop + query type is a proxy for "answers the same question"; two records can share labels and still differ, or differ in labels and still help. Baselines run only in this evaluation, never in the app.
