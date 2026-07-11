from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpe_cheating_detection.config import SequenceConfig  # noqa: E402
from hpe_cheating_detection.training import train_from_feature_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bi-LSTM cheating detection model.")
    parser.add_argument("--features", default="outputs/features/frame_features.csv", help="Feature CSV path.")
    parser.add_argument(
        "--model",
        default="models/cheating_bilstm_20260516_180325_all_videos.keras",
        help="Output model path.",
    )
    parser.add_argument("--sequence-length", type=int, default=30, help="Number of frames per sequence.")
    parser.add_argument("--sequence-stride", type=int, default=15, help="Step size between sequences.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Requested/manual threshold; training saves the best validation F2 threshold.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Video-level test split size.")
    parser.add_argument("--lstm-units", type=int, default=64, help="LSTM units per direction. Use 128 for the model_1 experiment.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SequenceConfig(
        sequence_length=args.sequence_length,
        sequence_stride=args.sequence_stride,
        suspicious_threshold=args.threshold,
    )
    results = train_from_feature_csv(
        feature_csv=args.features,
        model_path=args.model,
        sequence_config=config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
        lstm_units=args.lstm_units,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
