from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpe_cheating_detection.feature_extractor import iter_dataset_videos  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export sampled video frames for YOLO phone/book/chit annotation."
    )
    parser.add_argument("--dataset", default="dataset", help="Source normal/suspicious video dataset.")
    parser.add_argument(
        "--output",
        default="dataset_yolo/images/unlabeled",
        help="Output folder for frames to annotate.",
    )
    parser.add_argument("--every-seconds", type=float, default=1.0, help="Sample one frame every N seconds.")
    parser.add_argument("--max-per-video", type=int, default=30, help="Maximum frames to export per video.")
    return parser.parse_args()


def main() -> None:
    import cv2

    args = parse_args()
    source_root = (ROOT / args.dataset).resolve()
    output_root = (ROOT / args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    videos = list(iter_dataset_videos(source_root))
    if not videos:
        raise SystemExit(f"No videos found under {source_root}")

    total = 0
    for video_path, _label in videos:
        relative_name = video_path.resolve().relative_to(source_root).as_posix()
        safe_stem = "".join(char if char.isalnum() else "_" for char in Path(relative_name).with_suffix("").as_posix())
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Skipping unreadable video: {relative_name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(float(args.every_seconds) * fps)))
        frame_no = 0
        saved = 0
        while saved < args.max_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no % step != 0:
                continue
            output_path = output_root / f"{safe_stem}_frame_{frame_no:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved += 1
            total += 1
        cap.release()
        print(f"{relative_name}: exported {saved} frames")

    print(f"Exported {total} frames to {output_root}")


if __name__ == "__main__":
    main()
