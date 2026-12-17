"""Export a disjoint random sample of 40 flagged groups for manual grading."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from kisan_smriti.audit import AUDIT_SUMMARY


def review_reason(finding: dict) -> str:
    parts = [finding["reason"]]
    if finding["source"]:
        parts.extend([finding["source_item"], finding["source"]])
    parts.extend(f"{e['rid']} {e['excerpt']}" for e in finding["evidence"])
    return " · ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--review-dir", type=Path, default=Path("evaluation"))
    parser.add_argument("--grading", action="store_true", help="Read completed verdicts and report precision")
    args = parser.parse_args()
    (args.review_dir / "results").mkdir(parents=True, exist_ok=True)
    review = args.review_dir / "audit_conflicts.csv"
    path = args.index_dir / "audit.parquet"
    audit = pd.read_parquet(path)
    result = json.loads(pq.read_metadata(path).metadata[AUDIT_SUMMARY])
    calibration_ids = set()
    for file in args.review_dir.glob("audit_calibration_*.csv"):
        calibration_ids.update(pd.read_csv(file, dtype={"group_id": str})["group_id"])
    eligible = audit[~audit["group_id"].isin(calibration_ids)]
    sample = eligible.sample(n=min(40, len(eligible)), random_state=47)
    existing = pd.read_csv(review, keep_default_na=False) if review.exists() else None
    if not args.grading and (existing is None or not existing["verdict"].any()):
        records = pd.read_parquet(args.index_dir / "records.parquet")
        by_id = records.set_index("rid")[["QueryText", "KccAns", "Category", "StateName",
                                         "CreatedOn", "ans_script"]]
        sample.assign(
            records=[json.dumps(by_id.loc[list(ids)].reset_index().to_dict("records"), ensure_ascii=False)
                     for ids in sample["record_ids"]],
            flag_types=[", ".join(flags) for flags in sample["flags"]],
            flag_reasons=["\n".join(review_reason(finding) for finding in findings)
                          for findings in sample["findings"]],
            verdict="",
        )[["group_id", "crop", "flag_types", "flag_reasons", "records", "verdict"]].to_csv(
            review, index=False, encoding="utf-8-sig")
    precision = "not yet checked"
    if args.grading:
        graded = pd.read_csv(review, keep_default_na=False, dtype={"group_id": str})
        verdict = graded["verdict"]
        if (len(graded) != 40 or set(graded["group_id"]) != set(sample["group_id"])
                or not verdict.isin(["real conflict", "not a conflict"]).all()):
            parser.error("Grade all 40 sampled groups with real conflict or not a conflict.")
        precision = float(verdict.eq("real conflict").mean())
    result.update(sample_size=len(sample), human_precision=precision)
    (args.review_dir / "results" / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
