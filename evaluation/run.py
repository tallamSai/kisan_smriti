"""Evaluate Kisan Smriti against simple baselines on held-out KCC records.

Queries: native-script KCC answers that were never put in the index.
A retrieved record counts as relevant when it has the same Crop and the same QueryType
as the query's own record (labels assigned by KCC staff, not by us).

Run: python -m evaluation.run   (uses cached vectors only; makes no model calls)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OFFLINE", "1")

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from kisan_smriti import embed
from kisan_smriti.data import SCRIPT_NAMES
from evaluation.ablations import csls, hub_scores, prf
from kisan_smriti.insight import label_boost, route
from kisan_smriti.rank import script_means
from kisan_smriti.store import load_vectors, save_vectors
from kisan_smriti.data import usable_mask
from kisan_smriti.rank import answer_groups, support_counts

IDX = Path("data/index")
REPORTS = Path("evaluation/results")
K = 5
RNG = np.random.default_rng(17)
GROUPS = None  # distinct-answer ids, set in main()


def load():
    vecs = load_vectors(IDX).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    recs = pd.read_parquet(IDX / "records.parquet")
    vecs[~usable_mask(recs["KccAns"])] = 0.0  # same rule as the app: never shown or counted
    q = pd.read_parquet(IDX / "eval_queries.parquet")
    qv = embed.embed_texts(q["KccAns"].tolist(), "query")
    return vecs, recs, q, qv


def relevance(recs: pd.DataFrame, q: pd.DataFrame) -> np.ndarray:
    doc_lab = (recs["Crop"] + "|" + recs["QueryType"]).to_numpy()
    q_lab = (q["Crop"] + "|" + q["QueryType"]).to_numpy()
    return q_lab[:, None] == doc_lab[None, :]


def metrics(scores: np.ndarray, rel: np.ndarray) -> dict[str, np.ndarray]:
    top = np.argsort(-scores, axis=1)[:, :10]
    r = np.take_along_axis(rel, top, axis=1)
    p5 = r[:, :K].mean(axis=1)
    hit5 = r[:, :K].any(axis=1).astype(float)
    first = np.where(r.any(axis=1), r.argmax(axis=1) + 1, np.inf)
    mrr = np.where(np.isfinite(first), 1.0 / first, 0.0)
    return {"label_match@5": p5, "hit@5": hit5, "mrr@10": mrr, "top1": r[:, 0].astype(float)}


def ci(x: np.ndarray, n: int = 1000) -> tuple[float, float, float]:
    boots = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def trunc(v: np.ndarray, d: int) -> np.ndarray:
    v = v[:, :d]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def centred(v: np.ndarray, scripts, means) -> np.ndarray:
    out = v.copy()
    arr = np.asarray(scripts)
    for s in set(scripts):
        out[arr == s] -= means.get(s, means["__all__"])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def main() -> None:
    vecs, recs, q, qv = load()
    global GROUPS
    GROUPS = answer_groups(recs["KccAns"])
    rel = relevance(recs, q)
    test = (q["split"] == "test").to_numpy()
    dev = ~test
    docs_text = recs["doc"].tolist()
    q_text = q["KccAns"].tolist()

    methods: dict[str, np.ndarray] = {}
    # Random ranking: the chance level for this label space.
    methods["Random"] = RNG.random(rel.shape)
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    D = tf.fit_transform(docs_text)
    methods["Char n-gram TF-IDF"] = (tf.transform(q_text) @ D.T).toarray()
    bm = BM25Okapi([t.lower().split() for t in docs_text])
    methods["BM25 (words)"] = np.stack([bm.get_scores(t.lower().split()) for t in q_text])
    methods[f"Param 2 ({vecs.shape[1]} dims)"] = qv @ vecs.T
    for d in (512, 256):
        if d < vecs.shape[1]:
            methods[f"Param 2 ({d} dims)"] = trunc(qv, d) @ trunc(vecs, d).T
    means = script_means(vecs, recs["ans_script"].tolist())
    methods["Param 2 + script centering"] = (
        centred(qv, q["ans_script"], means) @ centred(vecs, recs["ans_script"], means).T
    )

    hubs = hub_scores(vecs)
    base = methods[f"Param 2 ({vecs.shape[1]} dims)"]
    methods["Param 2 + CSLS hub penalty"] = csls(base, hubs)
    q_prf = prf(qv, vecs)
    methods["Param 2 + feedback (Rocchio)"] = q_prf @ vecs.T
    methods["Param 2 + feedback + CSLS"] = csls(q_prf @ vecs.T, hubs)
    # Neighbour-label boost: lambda picked on dev only, from a small grid.
    qt_labels = recs["QueryType"].to_numpy()
    best_lam, best_dev = 0.0, -1.0
    for lam in (0.02, 0.05, 0.1):
        m = metrics(label_boost(base[dev], qt_labels, lam=lam), rel[dev])["label_match@5"].mean()
        if m > best_dev:
            best_lam, best_dev = lam, m
    methods[f"Param 2 + neighbour-label boost (lambda={best_lam}, set on dev)"] = label_boost(base, qt_labels, lam=best_lam)

    table = {}
    for name, s in methods.items():
        m = metrics(s[test], rel[test])
        table[name] = {k: ci(v) for k, v in m.items()}

    # Paired bootstrap: difference between two methods on the same test queries.
    def paired(a: str, b: str) -> tuple[float, float, float]:
        da = metrics(methods[a][test], rel[test])["label_match@5"]
        db = metrics(methods[b][test], rel[test])["label_match@5"]
        return ci(da - db)

    boost_name = next(n for n in methods if n.startswith("Param 2 + neighbour-label boost"))
    paired_tests = {
        "Param 2 minus char n-gram TF-IDF": paired(f"Param 2 ({vecs.shape[1]} dims)", "Char n-gram TF-IDF"),
        "Param 2 minus BM25": paired(f"Param 2 ({vecs.shape[1]} dims)", "BM25 (words)"),
        "Neighbour-label boost minus plain Param 2": paired(boost_name, f"Param 2 ({vecs.shape[1]} dims)"),
        "Rocchio feedback minus plain Param 2": paired("Param 2 + feedback (Rocchio)", f"Param 2 ({vecs.shape[1]} dims)"),
    }

    # Cross-script only: Indian-script questions searched against the English/romanised
    # records alone, so no answer can be found by sharing the question's script.
    latin = (recs["ans_script"] == "Latn").to_numpy()
    cross = {}
    for name in ("Char n-gram TF-IDF", "BM25 (words)", f"Param 2 ({vecs.shape[1]} dims)", boost_name):
        sc = np.where(latin[None, :], methods[name], -np.inf)
        m = metrics(sc[test], rel[test] & latin[None, :])
        cross[name] = {k: ci(v) for k, v in m.items()}

    # Real questions: call summaries of held-out records (mostly English), as users type them.
    questions = {}
    qpath = IDX / "eval_questions.parquet"
    if qpath.exists():
        qq_all = pd.read_parquet(qpath)
        # The first 30% calibrate the "no reliable answer" cut-off (dev); every number
        # reported here comes from the remaining 70% only (locked test).
        n_dev_q = int(0.3 * len(qq_all))
        qq = qq_all.iloc[n_dev_q:].reset_index(drop=True)
        try:
            qqv = embed.embed_texts(qq["QueryText"].tolist(), "query")
        except embed.OfflineMiss:
            qqv = None
        if qqv is not None:
            relq = relevance(recs, qq)
            main_name_q = f"Param 2 ({vecs.shape[1]} dims)"
            sq = {"Char n-gram TF-IDF": (tf.transform(qq["QueryText"].tolist()) @ D.T).toarray(),
                  "BM25 (words)": np.stack([bm.get_scores(t.lower().split()) for t in qq["QueryText"]]),
                  main_name_q: qqv @ vecs.T}
            sq["Param 2 + neighbour-label boost (disclosed, off in product)"] = label_boost(sq[main_name_q], qt_labels, lam=best_lam)
            for name, sc in sq.items():
                questions[name] = {k: ci(v) for k, v in metrics(sc, relq).items()}
            mq = metrics(sq[main_name_q], relq)["label_match@5"]
            questions["_paired_vs_tfidf"] = ci(mq - metrics(sq["Char n-gram TF-IDF"], relq)["label_match@5"])
            questions["_n"] = len(qq)
            questions["_n_dev_for_cutoff"] = n_dev_q
            # Does sending the instruction as an API field (product) beat pasting it into
            # the text (older form)? Same questions, paired bootstrap.
            try:
                embed.QUERY_MODE = "prefix"
                qpre = embed.embed_texts(qq["QueryText"].tolist(), "query")
            except embed.OfflineMiss:
                qpre = None
            finally:
                embed.QUERY_MODE = "field"
            if qpre is not None:
                m_pre = metrics(qpre @ vecs.T, relq)["label_match@5"]
                questions["_instruction_field_minus_prefix"] = ci(mq - m_pre)
                questions["_instruction_cosine_mean"] = float((qpre * qqv).sum(axis=1).mean())

    # Per-script results for the main method on the test split.
    main_name = f"Param 2 ({vecs.shape[1]} dims)"
    lex_name = "Char n-gram TF-IDF"
    per_script = {}
    for sc, g in q[test].groupby("ans_script"):
        ix = g.index.to_numpy()
        per_script[sc] = {
            "n": len(ix),
            "param2": float(metrics(methods[main_name][ix], rel[ix])["label_match@5"].mean()),
            "tfidf": float(metrics(methods[lex_name][ix], rel[ix])["label_match@5"].mean()),
        }

    # Routing: predict the query's QueryType and Crop from its nearest records.
    routing = {}
    tq = q[test].reset_index(drop=True)
    for fld in ("QueryType", "Crop"):
        majority = recs[fld].value_counts().index[0]
        row = {"majority_class": float((tq[fld] == majority).mean())}
        for name in (main_name, lex_name):
            sc = methods[name][test]
            pred = [route(sc[i], recs, fields=(fld,)).get(fld, ("", 0))[0] for i in range(len(tq))]
            row[name] = float((np.asarray(pred) == tq[fld].to_numpy()).mean())
        routing[fld] = row

    # Abstain threshold, chosen on the dev split only.
    s_dev = methods[main_name][dev]
    top_score = s_dev.max(axis=1)
    top1 = metrics(s_dev, rel[dev])["top1"]
    curve = []
    for t in np.quantile(top_score, np.linspace(0, 0.9, 10)):
        keep = top_score >= t
        curve.append({"threshold": round(float(t), 4), "coverage": float(keep.mean()),
                      "top1_precision": float(top1[keep].mean())})

    # Abstain threshold: keep 90% of in-domain dev questions answered (10th percentile of
    # their top scores). Chosen on dev only, then checked on the separate test sets below.
    threshold = float(np.quantile(top_score, 0.10))
    min_support = 0
    # Users type short questions, which score lower than long answers. When real questions
    # exist, set the cut-off on the first 30% of them (their dev part): keep 98% answered.
    qpath_ = IDX / "eval_questions.parquet"
    if qpath_.exists():
        try:
            qv_ = embed.embed_texts(pd.read_parquet(qpath_)["QueryText"].tolist(), "query")
            qtop = (qv_ @ vecs.T).max(axis=1)
            threshold = float(np.quantile(qtop[: int(0.3 * len(qtop))], 0.02))
            # Support: how many records clear the cut-off. Set on the same dev part only:
            # the 2nd percentile among dev questions that clear it (keeps ~98% of them).
            dev_s = qv_[: int(0.3 * len(qtop))] @ vecs.T
            cnt = support_counts(dev_s, threshold, GROUPS)[dev_s.max(axis=1) >= threshold]
            min_support = int(max(2, np.floor(np.quantile(cnt, 0.02))))
        except embed.OfflineMiss:
            pass
    # "High" match label: lowest score band whose top-1 precision on dev is at least 0.45.
    high = next((c["threshold"] for c in curve if c["top1_precision"] >= 0.45), curve[-1]["threshold"])
    settings_path = IDX / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    settings.update({
        "abstain_below": round(threshold, 4), "min_support": min_support,
        "dup_threshold": 0.95, "centre": False, "label_boost": 0.0, "high_match": high,
    })
    settings_path.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")

    # Native-script questions written by us (labels committed before any run).
    native = {}
    npath = Path(__file__).with_name("native_questions.csv")
    if npath.exists():
        nq = pd.read_csv(npath, keep_default_na=False)
        try:
            nv = embed.embed_texts(nq["query"].tolist(), "query")
        except embed.OfflineMiss:
            nv = None
        if nv is not None:
            def nrel(recs_, df):
                m = recs_["QueryType"].to_numpy()[None, :] == df["query_type"].to_numpy()[:, None]
                crop_ok = (recs_["Crop"].to_numpy()[None, :] == df["crop"].to_numpy()[:, None]) | (df["crop"].to_numpy()[:, None] == "")
                return m & crop_ok
            reln = nrel(recs, nq)
            sn = {"Param 2": nv @ vecs.T, "TF-IDF": (tf.transform(nq["query"].tolist()) @ D.T).toarray(),
                  "BM25": np.stack([bm.get_scores(t.lower().split()) for t in nq["query"]])}
            for name, sc in sn.items():
                native[name] = {k: ci(v) for k, v in metrics(sc, reln).items() if k in ("label_match@5", "hit@5", "top1")}
            mp = metrics(sn["Param 2"], reln)
            mt = metrics(sn["TF-IDF"], reln)
            native["_paired_vs_tfidf"] = ci(mp["label_match@5"] - mt["label_match@5"])
            native["_paired_hit_vs_tfidf"] = ci(mp["hit@5"] - mt["hit@5"])
            native["_per_lang"] = {l: {"n": int(len(ix)), "param2": float(mp["label_match@5"][ix].mean()),
                                       "tfidf": float(mt["label_match@5"][ix].mean())}
                                   for l, ix in nq.groupby("lang").indices.items()}
            sp = sn["Param 2"]
            native["_answered"] = float(((sp.max(axis=1) >= threshold) & (support_counts(sp, threshold, GROUPS) >= min_support)).mean())
            native["_n"] = len(nq)

    # Product path on the locked real-question test part: is an answer shown, and how often is
    # the route suggestion (vote of neighbours that clear the cut-off, at least 3) right?
    product = {}
    if questions:
        sc = sq[main_name_q]
        top_q = sc.max(axis=1)
        ok_q = (top_q >= threshold) & (support_counts(sc, threshold, GROUPS) >= min_support)
        product["answered"] = float(ok_q.mean())
        top1_ok = relq[np.arange(len(qq)), sc.argmax(axis=1)]
        product["top1_labels_match_when_answered"] = float(top1_ok[ok_q].mean())
        st_ = sq["Char n-gram TF-IDF"]
        for fld in ("QueryType", "Crop"):
            pred = [route(st_[i], recs, k=15, fields=(fld,)).get(fld, ("", 0))[0] for i in range(len(qq))]
            product[f"route_{fld}_tfidf_neighbours"] = float((np.asarray(pred) == qq[fld].to_numpy()).mean())
        for fld in ("QueryType", "Crop"):
            hits_, shown = [], 0
            for i in range(len(qq)):
                s_i = np.where(sc[i] >= threshold, sc[i], -np.inf)
                k = int(min(15, np.isfinite(s_i).sum()))
                if not ok_q[i] or k < 3:
                    continue
                shown += 1
                hits_.append(route(s_i, recs, k=k, fields=(fld,)).get(fld, ("", 0))[0] == qq.loc[i, fld])
            product[f"route_{fld}_shown"] = shown / len(qq)
            product[f"route_{fld}_accuracy"] = ci(np.asarray(hits_, dtype=float)) if hits_ else None
            product[f"route_{fld}_majority"] = float((qq[fld] == recs[fld].value_counts().index[0]).mean())

    # Team-written stress tests: romanised, code-mixed, hard negatives, out-of-domain.
    extra = pd.read_csv(Path(__file__).with_name("extra_queries.csv"), keep_default_na=False)
    stress = {}
    try:
        ev = embed.embed_texts(extra["query"].tolist(), "query")
    except embed.OfflineMiss:
        ev = None
    if ev is not None:
        es = ev @ vecs.T
        es_lex = (tf.transform(extra["query"].tolist()) @ D.T).toarray()
        for name, g in extra.groupby("set"):
            ix = g.index.to_numpy()
            if name == "no_answer":
                in_dom = es[extra["set"] != "no_answer"].max(axis=1)
                from scipy.stats import beta
                def refused(m):
                    return (m.max(axis=1) < threshold) | (support_counts(m, threshold, GROUPS) < min_support)
                n_ab = int(refused(es[ix]).sum())
                lo = float(beta.ppf(0.025, n_ab, len(ix) - n_ab + 1)) if n_ab else 0.0
                hi = float(beta.ppf(0.975, n_ab + 1, len(ix) - n_ab)) if n_ab < len(ix) else 1.0
                stress[name] = {"n": len(ix), "abstained": n_ab / len(ix), "abstained_ci95": [lo, hi],
                                "answered_in_domain": float((~refused(es[extra["set"] != "no_answer"])).mean()),
                                "missed": extra.loc[ix][~refused(es[ix])]["query"].tolist(),
                                "min_support": min_support}
                continue
            def lm(sc):
                top = np.argsort(-sc[ix], axis=1)[:, :K]
                ok = []
                for row, t in zip(g.itertuples(), top):
                    m = recs.iloc[t]["QueryType"].to_numpy() == row.query_type
                    if row.crop:
                        m &= recs.iloc[t]["Crop"].to_numpy() == row.crop
                    ok.append(m.mean())
                return float(np.mean(ok))
            stress[name] = {"n": len(ix), "param2": lm(es), "tfidf": lm(es_lex)}

    # Failure cases: test queries where Param 2's top result has the wrong labels.
    s_test = methods[main_name][test]
    qt = q[test].reset_index(drop=True)
    best = s_test.argmax(axis=1)
    wrong = [i for i in range(len(qt)) if not rel[test][i, best[i]]]
    fails = []
    for i in RNG.choice(wrong, size=min(5, len(wrong)), replace=False):
        d = recs.iloc[best[i]]
        fails.append({"query": qt.loc[i, "KccAns"][:160], "query_labels": f"{qt.loc[i, 'Crop']} / {qt.loc[i, 'QueryType']}",
                      "top_result": d["doc"][:160], "result_labels": f"{d['Crop']} / {d['QueryType']}",
                      "score": round(float(s_test[i, best[i]]), 3)})

    out = {"index_rows": len(recs), "test_queries": int(test.sum()), "dev_queries": int(dev.sum()),
           "methods": table, "per_script": per_script, "routing": routing, "stress": stress, "paired": paired_tests, "questions": questions, "product_path": product, "native_questions": native, "cross_script": cross, "abstain_threshold": threshold, "abstain_curve_dev": curve, "failures": fails}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORTS / "eval.md").write_text(render(out), encoding="utf-8")
    print(render(out))


def render(o: dict) -> str:
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}–{t[2]:.3f}]"
    lines = [
        "## How well it works",
        "",
        "*Kisan Smriti · Team Snack Overflow · author: tallamSai*",
        "",
        f"**Test set:** {o['test_queries']} held-out Kisan Call Centre answers written in Indian scripts "
        f"(neither the records nor their answer text are in the index), searched against {o['index_rows']:,} indexed records. "
        "A result is relevant when it has the same crop **and** the same query type as the query's own "
        "record, as labelled by KCC staff. Square brackets: 95% bootstrap confidence interval.",
        "",
        "| method | label match @5 | hit @5 | MRR @10 |",
        "|---|---|---|---|",
    ]
    for name, m in o["methods"].items():
        lines.append(f"| {name} | {f(m['label_match@5'])} | {f(m['hit@5'])} | {f(m['mrr@10'])} |")
    lines += ["", "**Paired difference in label match @5 (same test questions, 95% bootstrap CI; an interval above 0 means a real gain):**", "",
              "| comparison | difference |", "|---|---|"]
    for name, t in o.get("paired", {}).items():
        lines.append(f"| {name} | {t[0]:+.3f} [{t[1]:+.3f} to {t[2]:+.3f}] |")
    qs_ = o.get("questions", {})
    if qs_:
        lines += ["", f"**Real questions:** {qs_['_n']} call summaries of held-out records (how questions are actually phrased; all in Latin script), "
                  "same relevance rule.", "", "| method | label match @5 | hit @5 | MRR @10 |", "|---|---|---|---|"]
        for name, m in qs_.items():
            if not name.startswith("_"):
                lines.append(f"| {name} | {f(m['label_match@5'])} | {f(m['hit@5'])} | {f(m['mrr@10'])} |")
        t = qs_["_paired_vs_tfidf"]
        lines.append(f"\nParam 2 minus TF-IDF on these questions: {t[0]:+.3f} [{t[1]:+.3f} to {t[2]:+.3f}].")
        if "_instruction_field_minus_prefix" in qs_:
            t = qs_["_instruction_field_minus_prefix"]
            lines.append(f"\nInstruction sent as the API's `instruction` field minus instruction pasted into the text: "
                         f"{t[0]:+.3f} [{t[1]:+.3f} to {t[2]:+.3f}]; mean cosine between the two query vectors "
                         f"{qs_['_instruction_cosine_mean']:.3f} (below 1, so the server does use the field).")
    lines += ["", "**Cross-script only:** the same Indian-script questions searched against the English/romanised records alone, "
              "so a match cannot come from sharing the question's script.", "",
              "| method | label match @5 | hit @5 | MRR @10 |", "|---|---|---|---|"]
    for name, m in o.get("cross_script", {}).items():
        lines.append(f"| {name} | {f(m['label_match@5'])} | {f(m['hit@5'])} | {f(m['mrr@10'])} |")
    lines += ["", "**By script (label match @5, test split):**", "", "| script | queries | Param 2 | char TF-IDF |", "|---|---|---|---|"]
    for sc, r in sorted(o["per_script"].items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"| {SCRIPT_NAMES.get(sc, sc)} | {r['n']} | {r['param2']:.3f} | {r['tfidf']:.3f} |")
    lines += ["", "**Routing a call (test split):** accuracy of predicting the query's own label by a weighted vote of its 15 nearest records.", "",
              "| label | always guess the most common | Param 2 neighbours | char TF-IDF neighbours |", "|---|---|---|---|"]
    for fld, r in o.get("routing", {}).items():
        vals = list(r.values())
        lines.append(f"| {fld} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |")
    lines += ["", "**Saying \"no reliable answer\" (dev split):** raising the threshold trades coverage for precision.", "",
              "| threshold | questions answered | top-1 precision |", "|---|---|---|"]
    for c in o["abstain_curve_dev"]:
        lines.append(f"| {c['threshold']:.3f} | {c['coverage']:.0%} | {c['top1_precision']:.3f} |")
    st = o.get("stress", {})
    if st:
        lines += ["", "**Stress tests (questions written by our team, labels set by us before running):**", "",
                  "| set | questions | Param 2 label match @5 | char TF-IDF |", "|---|---|---|---|"]
        for name in ("romanised", "code_mixed", "hard_negative"):
            if name in st:
                lines.append(f"| {name.replace('_', ' ')} | {st[name]['n']} | {st[name]['param2']:.3f} | {st[name]['tfidf']:.3f} |")
        if "no_answer" in st:
            na = st["no_answer"]
            lines += ["", f"Out-of-domain questions (passport, cricket, recipes…): {na['abstained']:.0%} of {na['n']} correctly get "
                      f"\"no reliable answer\" at the threshold {o['abstain_threshold']:.3f} (set so 98% of real dev questions are answered); "
                      f"{na['answered_in_domain']:.0%} of the farming stress questions are still answered."]
    lines += ["", "**Where it fails (random sample of wrong top results, test split):**", ""]
    for x in o["failures"]:
        lines.append(f"- *{x['query']}* ({x['query_labels']}) → {x['top_result']} ({x['result_labels']}, score {x['score']})")
    lines += ["", "Limits: crop + query type is a proxy for \"answers the same question\"; two records can share labels "
              "and still differ, or differ in labels and still help. Baselines run only in this evaluation, never in the app."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
