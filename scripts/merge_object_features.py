from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


OBJECT_COLUMNS = [
    "phone_detected",
    "book_detected",
    "chit_detected",
    "laptop_detected",
    "extra_person_detected",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge object-detection columns from one feature CSV into another."
    )
    parser.add_argument("--base", required=True, help="Feature CSV that receives object columns.")
    parser.add_argument("--objects", required=True, help="Feature CSV that already has object detections.")
    parser.add_argument("--output", required=True, help="Merged output CSV path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = pd.read_csv(args.base)
    objects = pd.read_csv(args.objects)

    merge_keys = ["video_name", "frame_no"]
    missing_keys = [column for column in merge_keys if column not in base.columns or column not in objects.columns]
    if missing_keys:
        raise SystemExit(f"Missing merge keys: {missing_keys}")

    available_object_columns = [column for column in OBJECT_COLUMNS if column in objects.columns]
    if not available_object_columns:
        raise SystemExit("No object columns found in object feature CSV.")

    object_frame = objects[merge_keys + available_object_columns].copy()
    merged = base.drop(columns=[column for column in available_object_columns if column in base.columns])
    merged = merged.merge(object_frame, on=merge_keys, how="left")

    for column in OBJECT_COLUMNS:
        if column not in merged.columns:
            merged[column] = 0
        merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(0).astype("int32")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    print(f"Saved merged features: {output} ({len(merged)} rows)")
    print(f"Merged object columns: {available_object_columns}")


if __name__ == "__main__":
    main()
