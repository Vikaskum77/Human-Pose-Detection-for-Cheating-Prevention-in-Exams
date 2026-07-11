from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


BASE_FEATURE_COLUMNS = [
    "head_left",
    "head_right",
    "head_down",
    "head_up",
    "face_missing",
    "hand_near_face",
    "body_lean_left",
    "body_lean_right",
    "phone_detected",
    "book_detected",
    "chit_detected",
    "laptop_detected",
    "extra_person_detected",
]


POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


POSE_LANDMARK_COLUMNS = [
    f"pose_{name}_{axis}"
    for name in POSE_LANDMARK_NAMES
    for axis in ("x", "y", "z", "visibility")
]


POSE_MOTION_COLUMNS = [
    f"pose_{name}_d{axis}"
    for name in POSE_LANDMARK_NAMES
    for axis in ("x", "y", "z")
]


FEATURE_COLUMNS = [
    *BASE_FEATURE_COLUMNS,
    *POSE_LANDMARK_COLUMNS,
    *POSE_MOTION_COLUMNS,
]


CSV_COLUMNS = [
    "video_name",
    "video_path",
    "frame_no",
    "timestamp_sec",
    *FEATURE_COLUMNS,
    "primary_reason",
    "label",
]


@dataclass(frozen=True)
class DetectionConfig:
    frame_stride: int = 1
    yolo_model_name: str = "models/exam_objects_yolov8.pt"
    yolo_fallback_model_name: str = "yolov8n.pt"
    yolo_confidence: float = 0.20
    phone_confidence: float = 0.18
    book_confidence: float = 0.28
    chit_confidence: float = 0.25
    laptop_confidence: float = 0.28
    extra_person_confidence: float = 0.60
    extra_person_min_box_area_ratio: float = 0.05
    head_x_threshold: float = 0.035
    head_y_threshold: float = 0.035
    body_lean_threshold: float = 0.08
    hand_face_distance_threshold: float = 0.18
    phone_classes: tuple[str, ...] = ("cell phone", "phone", "mobile phone", "mobile_phone", "cellphone")
    book_classes: tuple[str, ...] = ("book", "notebook", "copy")
    chit_classes: tuple[str, ...] = ("chit", "cheat sheet", "cheat_sheet", "paper", "note")
    laptop_classes: tuple[str, ...] = ("laptop",)
    person_classes: tuple[str, ...] = ("person",)


@dataclass(frozen=True)
class SequenceConfig:
    sequence_length: int = 30
    sequence_stride: int = 15
    suspicious_threshold: float = 0.50
