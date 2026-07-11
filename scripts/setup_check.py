from __future__ import annotations

import importlib
import sys
from pathlib import Path


REQUIRED_MODULES = {
    "cv2": "OpenCV video processing",
    "mediapipe": "MediaPipe pose, face, and hand landmarks",
    "ultralytics": "YOLOv8 object detection",
    "tensorflow": "Bi-LSTM model training and prediction",
    "numpy": "Numerical arrays",
    "pandas": "CSV and dataframe processing",
    "sklearn": "Train/test split and metrics",
    "fastapi": "API backend for React dashboard",
    "uvicorn": "Local API server",
}


def check_module(module_name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return False, str(exc)
    version = getattr(module, "__version__", "installed")
    return True, str(version)


def count_videos(folder: Path) -> int:
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if not folder.exists():
        return 0
    return sum(1 for path in folder.rglob("*") if path.suffix.lower() in extensions)


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info >= (3, 13):
        print("Note: if TensorFlow or MediaPipe installation fails, use Python 3.10 or 3.11.")

    print("\nDependencies:")
    missing: list[str] = []
    for module_name, purpose in REQUIRED_MODULES.items():
        ok, detail = check_module(module_name)
        status = "OK" if ok else "MISSING"
        print(f"  {status:7} {module_name:12} - {purpose} ({detail})")
        if not ok:
            missing.append(module_name)

    print("\nDataset:")
    normal_count = count_videos(Path("dataset/normal"))
    suspicious_count = count_videos(Path("dataset/suspicious"))
    print(f"  normal videos:     {normal_count}")
    print(f"  suspicious videos: {suspicious_count}")

    if missing:
        print("\nInstall missing dependencies with:")
        print("  pip install -r requirements.txt")

    if normal_count == 0 or suspicious_count == 0:
        print("\nAdd videos to both dataset/normal and dataset/suspicious before training.")


if __name__ == "__main__":
    main()
