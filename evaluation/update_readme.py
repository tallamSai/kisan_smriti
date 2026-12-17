"""Refresh the README headline and product measurements from committed evaluation results."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation/results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def main():
    shown, calibration, audit = read("shown"), read("search_calibration"), read("audit")
    real = shown["real_questions"]["app_default"]
    native = shown["native_questions"]["app_default"]
    off_topic = shown["off_topic"]
    headline = (
        f"**{real['any_of_5']:.1%}** of held-out real questions had a matching card in the first five · "
        f"**{native['first_card']:.1%}** first-card accuracy on native-script questions · "
        f"**{off_topic['refused']:.1%}** of off-topic questions refused. "
        "[Product results](evaluation/results/shown.json)"
    )
    precision = audit["human_precision"]
    if precision != "not yet checked":
        precision = f"{precision:.1%}"
    threshold = "accepted by the grouping review" if audit["calibrated"] else "provisional pending grouping review"
    product = [
        "**What the app shows.** A match uses the stored crop and query-type labels. "
        "Right after one click is the share of all questions with a matching group among the options. "
        "The last column counts only prompts that displayed options.",
        "",
        "| Split | First card, before → current | Hit@3, before → current | Hit@5, before → current | Options shown | Right after one click | Right when shown |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    crop = tuple(calibration["selected_crop"])
    options = tuple(calibration["selected_options"])
    selected_options = calibration["options"][str(options)]["overall"]
    start = calibration["crop"]["None"]["overall"]

    def row(label, before, after, hit):
        right = after["right_when_options_shown"]
        conditional = f"{right:.1%}" if right is not None else "—"
        return (f"| {label} ({after['n']}) | {before['first_card']:.1%} → {after['first_card']:.1%} | "
                f"{before['any_of_3']:.1%} → {after['any_of_3']:.1%} | "
                f"{before[hit]:.1%} → {after[hit]:.1%} | {after['options_shown']:.1%} | "
                f"{after['right_after_one_click']:.1%} | {conditional} |")

    product.append(row("Calibration", start, selected_options, "hit@5"))
    for name, key in [("Real questions", "real_questions"), ("Native-script questions", "native_questions"),
                      ("Answers used as queries", "answer_queries")]:
        values = shown[key]
        product.append(row(name, values["before_changes"], values["app_default"], "any_of_5"))

    product += [
        "",
        "Search calibration uses the real-question and answer-query development splits. "
        "The options metric uses the same crop and query-type proxy as first-card accuracy.",
        "",
        f"The crop dictionary uses a minimum of {crop[0]} archive questions and a {crop[1]:.0%} "
        f"crop association ratio. Problem choices use {options[0]:g} cosine similarity and a {options[1]:g} "
        "leading-score margin. [Calibration results](evaluation/results/search_calibration.json)",
        "",
        f"**Advice audit.** {audit['flagged_groups']:,} flagged groups include "
        f"{audit['dose_conflict_groups']:,} with dose conflicts and "
        f"{audit['violation_groups']:,} with a PPQS ban finding. After collapsing duplicate evidence, "
        f"{audit['violation_answers']:,} answers were flagged for a ban and "
        f"{audit['check_before_reuse_answers']:,} other answers were marked check before reuse. "
        f"Numeric crop codes excluded {audit['numeric_crop_records_excluded']:,} source records "
        f"and {audit['numeric_crop_groups_excluded']:,} otherwise eligible groups. "
        f"The {audit['threshold']:g} cosine threshold is {threshold}. "
        f"Human conflict precision on {audit['sample_size']} sampled flagged groups is **{precision}**. "
        "[Audit results](evaluation/results/audit.json)",
    ]
    path = ROOT / "README.md"
    readme = path.read_text(encoding="utf-8")
    for tag, body in [("headline-results", headline), ("product-results", "\n".join(product))]:
        start, end = f"<!-- {tag}:start -->", f"<!-- {tag}:end -->"
        readme, replacements = re.subn(f"{start}.*?{end}", lambda _: f"{start}\n{body}\n{end}", readme, flags=re.S)
        if replacements != 1:
            raise ValueError(f"Expected one README block for {tag}")
    path.write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
