"""Write what the product actually returned for every test query (the full product path:
Engine.ask with its cut-off, support check, grouping and routing).

Outputs, one CSV per set, in evaluation/outputs/:
- real_questions.csv : the 70% of held-out real questions not used for calibration
- stress.csv         : romanised, code-mixed, hard-negative and off-topic questions
- examples.csv       : the 12 example questions shown in the app
- script_queries.csv : the held-out Indian-script test questions (answers used as queries)

Each row: the query, whether an answer was shown, the top 3 results (call summary, crop,
query type, answer script, similarity), whether each result has the query's crop and query
type (the proxy relevance used in the report), and the route suggestion.
Stored vectors only; no model call.
"""

import os

os.environ["OFFLINE"] = "1"  # stored vectors only: this script never calls a model

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "app"))

from kisan_smriti.engine import Engine  # noqa: E402
from presets import PRESETS  # noqa: E402

OUT = ROOT / "evaluation" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
eng = Engine()


def run(rows, **opts):
    out = []
    for r in rows:
        a = eng.ask(r["query"], **opts)
        row = {"set": r.get("set", ""), "query": r["query"], "expected_crop": r.get("crop", ""),
               "expected_query_type": r.get("query_type", ""),
               "answer_shown": not a.result.abstained, "top_score": round(a.result.top_score, 4)}
        hits5 = a.result.hits[:5]
        row["options_shown"] = bool(a.options)
        if row["expected_crop"] or row["expected_query_type"]:
            relevant_ids = {h.row["rid"] for h in a.ordered_hits
                            if (not row["expected_query_type"] or h.row["QueryType"] == row["expected_query_type"])
                            and (not row["expected_crop"] or h.row["Crop"] == row["expected_crop"])}
            row["right_after_one_click"] = any(relevant_ids.intersection(o.record_ids) for o in a.options)
        if row["expected_crop"] or row["expected_query_type"]:
            row["match_in_5"] = [((not row["expected_query_type"] or h.row["QueryType"] == row["expected_query_type"]) and
                                  (not row["expected_crop"] or h.row["Crop"] == row["expected_crop"])) for h in hits5]
        for i, h in enumerate(a.result.hits[:3], 1):
            m = h.row
            ok = (not row["expected_query_type"] or m["QueryType"] == row["expected_query_type"]) and \
                 (not row["expected_crop"] or m["Crop"] == row["expected_crop"])
            row.update({f"r{i}_summary": m["QueryText"], f"r{i}_crop": m["Crop"], f"r{i}_query_type": m["QueryType"],
                        f"r{i}_script": m["ans_script"], f"r{i}_similarity": round(h.score, 4),
                        f"r{i}_labels_match": ok if (row["expected_crop"] or row["expected_query_type"]) else ""})
        rt = {k: v for k, v in a.routing.items() if not k.startswith("_")}
        row["route_query_type"] = rt.get("QueryType", ("", 0))[0]
        row["route_crop"] = rt.get("Crop", ("", 0))[0]
        out.append(row)
    return pd.DataFrame(out)


qq = pd.read_parquet(ROOT / "data" / "index" / "eval_questions.parquet")
qq = qq.iloc[int(0.3 * len(qq)):]
real = run([{"set": "real", "query": t, "crop": c, "query_type": y}
            for t, c, y in zip(qq["QueryText"], qq["Crop"], qq["QueryType"])])
real.drop(columns=["match_in_5"]).to_csv(OUT / "real_questions.csv", index=False, encoding="utf-8-sig")
extra = pd.read_csv(Path(__file__).with_name("extra_queries.csv"), keep_default_na=False)
stress = run(extra.to_dict("records"))
stress.drop(columns=["match_in_5"], errors="ignore").to_csv(OUT / "stress.csv", index=False, encoding="utf-8-sig")
ex = run([{"set": label, "query": q} for label, q, *_ in PRESETS])
ex.to_csv(OUT / "examples.csv", index=False, encoding="utf-8-sig")
sq = pd.read_parquet(ROOT / "data" / "index" / "eval_queries.parquet")
sq = sq[sq["split"] == "test"]
script_rows = [{"set": s, "query": t, "crop": c, "query_type": y}
               for s, t, c, y in zip(sq["ans_script"], sq["KccAns"], sq["Crop"], sq["QueryType"])]
scr = run(script_rows)
scr.drop(columns=["match_in_5"]).to_csv(OUT / "script_queries.csv", index=False, encoding="utf-8-sig")

shown = real[real["answer_shown"]]
print(f"real: {len(real)} questions, answer shown for {len(shown)}; "
      f"top result has matching labels for {shown['r1_labels_match'].astype(bool).mean():.1%} of those")
na = stress[stress["set"] == "no_answer"]
print(f"off-topic: {len(na)}, refused {(~na['answer_shown']).mean():.1%}")

# Native-script questions (written by us; labels committed before any run).
nq = pd.read_csv(Path(__file__).with_name("native_questions.csv"), keep_default_na=False)
nat_rows = [{"set": l, "query": t, "crop": c, "query_type": y}
            for l, t, c, y in zip(nq["lang"], nq["query"], nq["crop"], nq["query_type"])]
native = run(nat_rows)
native.drop(columns=["match_in_5"]).to_csv(OUT / "native_questions.csv", index=False, encoding="utf-8-sig")

# What the app shows, measured in both orders: the default (same script first for questions in
# an Indian script; banned-pesticide answers moved down) and the plain order of meaning.
import json  # noqa: E402

import numpy as np  # noqa: E402


def shown(df, *, report_options=True):
    m = [list(x) + [False] * (5 - len(x)) for x in df["match_in_5"]]
    m = np.array(m, dtype=bool)
    result = {"n": len(df), "answered": float(df["answer_shown"].mean()), "first_card": float(m[:, 0].mean()),
              "any_of_3": float(m[:, :3].any(axis=1).mean()), "any_of_5": float(m.any(axis=1).mean()),
              "label_match@5": float(m.mean())}
    if report_options:
        prompts = df["options_shown"]
        result.update(options_shown=float(prompts.mean()),
                      right_after_one_click=float(df["right_after_one_click"].mean()),
                      right_when_options_shown=(float(df.loc[prompts, "right_after_one_click"].mean())
                                                if prompts.any() else None))
    return result


real_rows = [{"set": "real", "query": t, "crop": c, "query_type": y}
             for t, c, y in zip(qq["QueryText"], qq["Crop"], qq["QueryType"])]
res = {"off_topic": {"n": len(na), "refused": float((~na["answer_shown"]).mean())}}
for name, rows, df in (("real_questions", real_rows, real), ("native_questions", nat_rows, native),
                       ("answer_queries", script_rows, scr)):
    res[name] = {
        "app_default": shown(df),
        "before_changes": shown(run(rows, use_crop_aliases=False), report_options=False),
        "plain_order": shown(run(rows, prefer_script=False, demote_banned=False,
                                 prefer_route_crop=False), report_options=False),
    }
(ROOT / "evaluation" / "results" / "shown.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
