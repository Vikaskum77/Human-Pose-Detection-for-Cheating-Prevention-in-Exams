from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO for exam objects such as phone, book, and chit."
    )
    parser.add_argument(
        "--data",
        default="dataset_yolo/exam_objects.yaml",
        help="YOLO dataset YAML with train/val image folders and class names.",
    )
    parser.add_argument("--base-model", default="yolov8n.pt", help="Starting YOLO model.")
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Training batch size.")
    parser.add_argument("--project", default="outputs/yolo", help="YOLO training output folder.")
    parser.add_argument("--name", default="exam_objects", help="YOLO run name.")
    parser.add_argument(
        "--output",
        default="models/exam_objects_yolov8.pt",
        help="Where to copy the best trained weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = (ROOT / args.data).resolve()
    if not data_path.exists():
        raise SystemExit(
            f"Dataset YAML not found: {data_path}\n"
            "Create YOLO labels first. See dataset_yolo/README.md."
        )

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str((ROOT / args.project).resolve()),
        name=args.name,
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise SystemExit(f"Training finished, but best weights were not found: {best_weights}")

    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, output_path)
    print(f"Saved fine-tuned YOLO weights: {output_path}")


if __name__ == "__main__":
    main()
