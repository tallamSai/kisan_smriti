"""Build the offline advice audit and its separate 30-group calibration sample."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from kisan_smriti.audit import AUDIT_COLUMNS, AUDIT_SUMMARY, build_groups
from kisan_smriti.store import load_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--review-dir", type=Path, default=Path("evaluation"))
    parser.add_argument("--threshold", type=float, default=0.90,
                        help="Candidate cosine threshold, provisional until human review")
    args = parser.parse_args()
    args.review_dir.mkdir(parents=True, exist_ok=True)
    suffix = str(args.threshold).replace(".", "_")
    review = args.review_dir / f"audit_calibration_{suffix}.csv"
    records = pd.read_parquet(args.index_dir / "records.parquet")
    settings_path = args.index_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    exclusions = {}
    groups = list(build_groups(records, load_vectors(args.index_dir), args.threshold,
                               dup_threshold=settings.get("dup_threshold", 0.95), exclusions=exclusions))
    grouped = pd.DataFrame([g for g in groups if len(g["record_ids"]) > 1], columns=AUDIT_COLUMNS)
    sample = grouped.sample(n=min(30, len(grouped)), random_state=19)
    by_id = records.set_index("rid")[["QueryText", "KccAns", "StateName", "CreatedOn", "ans_script"]]
    sample = sample.assign(records=[
        json.dumps(by_id.loc[ids].reset_index().to_dict("records"), ensure_ascii=False)
        for ids in sample["record_ids"]
    ], verdict="")
    existing = pd.read_csv(review, keep_default_na=False) if review.exists() else None
    if existing is None or not existing["verdict"].any():
        sample[["group_id", "crop", "records", "verdict"]].to_csv(review, index=False, encoding="utf-8-sig")
    checked = pd.read_csv(review, keep_default_na=False, dtype={"group_id": str})
    verdicts = checked.set_index("group_id")["verdict"]
    expected_records = sample.set_index("group_id")["records"].to_dict()
    reviewed_records = checked.set_index("group_id")["records"].to_dict()
    passed = (len(sample) == len(verdicts) == 30 and verdicts.index.is_unique
              and expected_records == reviewed_records
              and verdicts.isin(["same problem", "different problems"]).all()
              and int(verdicts.eq("same problem").sum()) >= 27)
    flagged = [g for g in groups if g["flags"]]
    audit = pd.DataFrame(flagged, columns=AUDIT_COLUMNS)
    audit["threshold"] = args.threshold
    audit["calibrated"] = passed
    summary = {
        "flagged_groups": len(flagged),
        "dose_conflict_groups": sum("dose" in g["flags"] for g in flagged),
        "violation_groups": sum("violation" in g["flags"] for g in flagged),
        "violation_answers": sum(len(g["violation_record_ids"]) for g in groups),
        "check_before_reuse_answers": sum(len(g["check_record_ids"]) for g in groups),
        **exclusions,
        "threshold": args.threshold,
        "calibrated": bool(passed),
    }
    table = pa.Table.from_pandas(audit, preserve_index=False)
    metadata = {**table.schema.metadata, AUDIT_SUMMARY: json.dumps(summary).encode("utf-8")}
    pq.write_table(table.replace_schema_metadata(metadata), args.index_dir / "audit.parquet")
    print(f"{len(flagged)} flagged groups; human calibration {'passed' if passed else 'pending or below target'}")


if __name__ == "__main__":
    main()
