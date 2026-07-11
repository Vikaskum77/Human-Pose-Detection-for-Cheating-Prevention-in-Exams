from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpe_cheating_detection.config import SequenceConfig  # noqa: E402
from hpe_cheating_detection.inference import predict_video  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict suspicious behavior in a single video.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--model",
        default="models/cheating_bilstm_20260516_180325_all_videos.keras",
        help="Trained model path.",
    )
    parser.add_argument("--output", default="outputs/predictions/prediction_log.csv", help="Output prediction CSV.")
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Number of frames per sequence. Defaults to model metadata when available.",
    )
    parser.add_argument(
        "--sequence-stride",
        type=int,
        default=None,
        help="Step size between sequences. Defaults to model metadata when available.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Suspicious probability threshold. Defaults to model metadata when available.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="Process every Nth frame. Defaults to the trained model metadata when available.",
    )
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO object detection.")
    return parser.parse_args()


def load_model_metadata(model_path: str | Path) -> dict[str, object]:
    metadata_path = Path(model_path).with_suffix(".metadata.json")
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    args = parse_args()
    metadata = load_model_metadata(args.model)
    config = SequenceConfig(
        sequence_length=int(args.sequence_length or metadata.get("sequence_length", 30)),
        sequence_stride=int(args.sequence_stride or metadata.get("sequence_stride", 15)),
        suspicious_threshold=float(args.threshold or metadata.get("suspicious_threshold", 0.50)),
    )
    result = predict_video(
        video_path=args.video,
        model_path=args.model,
        sequence_config=config,
        output_csv=args.output,
        use_yolo=not args.no_yolo,
        frame_stride=args.frame_stride,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
