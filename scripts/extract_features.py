from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpe_cheating_detection.feature_extractor import (  # noqa: E402
    CheatingFeatureExtractor,
    iter_dataset_videos,
    validate_feature_rows,
)
from hpe_cheating_detection.config import DetectionConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frame-level features from exam videos.")
    parser.add_argument("--dataset", default="dataset", help="Dataset folder with normal/suspicious subfolders.")
    parser.add_argument("--output", default="outputs/features/frame_features.csv", help="Output CSV path.")
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every Nth frame.")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO object detection.")
    parser.add_argument(
        "--yolo-model",
        default=None,
        help="YOLO model path/name for object features. Defaults to the project custom model if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frame_stride < 1:
        raise SystemExit("--frame-stride must be 1 or greater.")

    dataset_root = Path(args.dataset).resolve()
    videos = list(iter_dataset_videos(dataset_root))
    if not videos:
        raise SystemExit("No videos found. Add files under dataset/normal and dataset/suspicious.")

    label_counts = {
        "normal": sum(1 for _, label in videos if label == 0),
        "suspicious": sum(1 for _, label in videos if label == 1),
    }
    if label_counts["normal"] == 0 or label_counts["suspicious"] == 0:
        raise SystemExit("Dataset must contain videos in both normal and suspicious folders.")

    detection_config = DetectionConfig(
        frame_stride=args.frame_stride,
        yolo_model_name=args.yolo_model or DetectionConfig().yolo_model_name,
    )
    extractor = CheatingFeatureExtractor(config=detection_config, use_yolo=not args.no_yolo)
    all_rows: list[dict[str, object]] = []
    video_summaries: list[dict[str, object]] = []
    try:
        for video_path, label in videos:
            video_name = video_path.resolve().relative_to(dataset_root).as_posix()
            print(f"Processing {video_name} | label={label}")
            rows = extractor.extract_video(
                video_path,
                label=label,
                frame_stride=args.frame_stride,
                video_name=video_name,
            )
            all_rows.extend(rows)
            video_summaries.append(
                {
                    "video_name": video_name,
                    "label": label,
                    "frames_processed": len(rows),
                }
            )
            print(f"  frames processed: {len(rows)}")
    finally:
        extractor.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(validate_feature_rows(all_rows))
    df.to_csv(output, index=False)
    print(f"Saved features: {output} ({len(df)} rows)")

    summary_path = output.with_suffix(".summary.json")
    summary = {
        "dataset": str(dataset_root),
        "output": str(output),
        "frame_stride": args.frame_stride,
        "use_yolo": not args.no_yolo,
        "yolo_model": detection_config.yolo_model_name,
        "video_counts": label_counts,
        "rows": int(len(df)),
        "videos": video_summaries,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved extraction summary: {summary_path}")


if __name__ == "__main__":
    main()
