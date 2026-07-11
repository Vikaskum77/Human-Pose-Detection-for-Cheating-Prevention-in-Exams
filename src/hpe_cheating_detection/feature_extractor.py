from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import CSV_COLUMNS, DetectionConfig, FEATURE_COLUMNS, POSE_LANDMARK_NAMES, PROJECT_ROOT, VIDEO_EXTENSIONS


@dataclass
class FrameFeatures:
    video_name: str
    video_path: str
    frame_no: int
    timestamp_sec: float
    head_left: int = 0
    head_right: int = 0
    head_down: int = 0
    head_up: int = 0
    face_missing: int = 0
    hand_near_face: int = 0
    body_lean_left: int = 0
    body_lean_right: int = 0
    phone_detected: int = 0
    book_detected: int = 0
    chit_detected: int = 0
    laptop_detected: int = 0
    extra_person_detected: int = 0
    primary_reason: str = "normal"
    label: int = -1
    landmark_features: dict[str, float] = field(default_factory=dict, repr=False)

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        landmark_features = row.pop("landmark_features", {})
        row.update(landmark_features)
        return row


class CheatingFeatureExtractor:
    """Extract pose, face, hand, and object features from exam video frames."""

    def __init__(self, config: DetectionConfig | None = None, use_yolo: bool = True) -> None:
        self.config = config or DetectionConfig()
        self.use_yolo = use_yolo

        import cv2
        import mediapipe as mp

        self.cv2 = cv2
        self.mp = mp

        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.yolo = None
        self.previous_pose_by_video: dict[str, dict[str, float]] = {}
        if use_yolo:
            from ultralytics import YOLO

            self.yolo = YOLO(self._resolve_yolo_model_name())

    def close(self) -> None:
        self.pose.close()
        self.face_mesh.close()
        self.hands.close()

    def extract_video(
        self,
        video_path: str | Path,
        label: int = -1,
        frame_stride: int | None = None,
        video_name: str | None = None,
    ) -> list[dict[str, object]]:
        video_path = Path(video_path)
        stride = frame_stride or self.config.frame_stride
        if stride < 1:
            raise ValueError("frame_stride must be 1 or greater.")

        video_identifier = video_name or video_path.name
        self.previous_pose_by_video.pop(video_identifier, None)
        cap = self.cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(self.cv2.CAP_PROP_FPS) or 30.0
        rows: list[dict[str, object]] = []
        frame_no = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                if frame_no % stride != 0:
                    continue
                timestamp_sec = frame_no / fps
                features = self.extract_frame(
                    frame=frame,
                    video_name=video_identifier,
                    video_path=str(video_path),
                    frame_no=frame_no,
                    timestamp_sec=timestamp_sec,
                    label=label,
                )
                rows.append(features.to_row())
        finally:
            cap.release()

        return rows

    def extract_frame(
        self,
        frame: np.ndarray,
        video_name: str = "",
        video_path: str = "",
        frame_no: int = 0,
        timestamp_sec: float = 0.0,
        label: int = -1,
        detect_objects: bool = True,
    ) -> FrameFeatures:
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        pose_result = self.pose.process(rgb)
        face_result = self.face_mesh.process(rgb)
        hands_result = self.hands.process(rgb)

        features = FrameFeatures(
            video_name=video_name,
            video_path=video_path,
            frame_no=frame_no,
            timestamp_sec=round(timestamp_sec, 3),
            label=label,
        )

        self._add_face_features(features, face_result)
        self._add_pose_features(features, pose_result)
        self._add_hand_features(features, face_result, hands_result)
        if detect_objects and self.yolo is not None:
            self._add_object_features(features, frame)

        features.primary_reason = self._primary_reason(features)
        return features

    def _add_face_features(self, features: FrameFeatures, face_result: object) -> None:
        if not getattr(face_result, "multi_face_landmarks", None):
            features.face_missing = 1
            return

        landmarks = face_result.multi_face_landmarks[0].landmark
        nose = landmarks[1]
        left_face = landmarks[234]
        right_face = landmarks[454]
        forehead = landmarks[10]
        chin = landmarks[152]

        face_center_x = (left_face.x + right_face.x) / 2
        face_height = max(abs(chin.y - forehead.y), 1e-6)

        x_offset = nose.x - face_center_x
        y_offset = (nose.y - forehead.y) / face_height

        if x_offset > self.config.head_x_threshold:
            features.head_right = 1
        elif x_offset < -self.config.head_x_threshold:
            features.head_left = 1

        if y_offset > 0.60 + self.config.head_y_threshold:
            features.head_down = 1
        elif y_offset < 0.48 - self.config.head_y_threshold:
            features.head_up = 1

    def _add_pose_features(self, features: FrameFeatures, pose_result: object) -> None:
        if not getattr(pose_result, "pose_landmarks", None):
            self.previous_pose_by_video.pop(features.video_name, None)
            return

        lm = pose_result.pose_landmarks.landmark
        pose_lm = self.mp.solutions.pose.PoseLandmark
        left_shoulder = lm[pose_lm.LEFT_SHOULDER.value]
        right_shoulder = lm[pose_lm.RIGHT_SHOULDER.value]
        left_hip = lm[pose_lm.LEFT_HIP.value]
        right_hip = lm[pose_lm.RIGHT_HIP.value]

        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        hip_center_x = (left_hip.x + right_hip.x) / 2
        lean = shoulder_center_x - hip_center_x

        if lean > self.config.body_lean_threshold:
            features.body_lean_right = 1
        elif lean < -self.config.body_lean_threshold:
            features.body_lean_left = 1

        current_pose = self._normalized_pose_landmarks(lm)
        previous_pose = self.previous_pose_by_video.get(features.video_name)
        motion_pose = self._pose_motion_features(current_pose, previous_pose)
        features.landmark_features.update(current_pose)
        features.landmark_features.update(motion_pose)
        self.previous_pose_by_video[features.video_name] = current_pose

    def _normalized_pose_landmarks(self, landmarks: object) -> dict[str, float]:
        pose_lm = self.mp.solutions.pose.PoseLandmark
        left_shoulder = landmarks[pose_lm.LEFT_SHOULDER.value]
        right_shoulder = landmarks[pose_lm.RIGHT_SHOULDER.value]
        left_hip = landmarks[pose_lm.LEFT_HIP.value]
        right_hip = landmarks[pose_lm.RIGHT_HIP.value]

        center_x = (left_shoulder.x + right_shoulder.x + left_hip.x + right_hip.x) / 4
        center_y = (left_shoulder.y + right_shoulder.y + left_hip.y + right_hip.y) / 4
        center_z = (left_shoulder.z + right_shoulder.z + left_hip.z + right_hip.z) / 4
        shoulder_width = float(
            np.linalg.norm(
                np.array([left_shoulder.x - right_shoulder.x, left_shoulder.y - right_shoulder.y])
            )
        )
        torso_height = abs(((left_hip.y + right_hip.y) / 2) - ((left_shoulder.y + right_shoulder.y) / 2))
        scale = max(shoulder_width, float(torso_height), 1e-3)

        normalized: dict[str, float] = {}
        for index, name in enumerate(POSE_LANDMARK_NAMES):
            point = landmarks[index]
            normalized[f"pose_{name}_x"] = round(float((point.x - center_x) / scale), 6)
            normalized[f"pose_{name}_y"] = round(float((point.y - center_y) / scale), 6)
            normalized[f"pose_{name}_z"] = round(float((point.z - center_z) / scale), 6)
            normalized[f"pose_{name}_visibility"] = round(float(getattr(point, "visibility", 0.0)), 6)
        return normalized

    def _pose_motion_features(
        self,
        current_pose: dict[str, float],
        previous_pose: dict[str, float] | None,
    ) -> dict[str, float]:
        motion: dict[str, float] = {}
        for name in POSE_LANDMARK_NAMES:
            for axis in ("x", "y", "z"):
                column = f"pose_{name}_{axis}"
                if previous_pose is None:
                    motion[f"pose_{name}_d{axis}"] = 0.0
                else:
                    previous_value = float(previous_pose.get(column, 0.0))
                    motion[f"pose_{name}_d{axis}"] = round(float(current_pose.get(column, 0.0)) - previous_value, 6)
        return motion

    def _add_hand_features(
        self,
        features: FrameFeatures,
        face_result: object,
        hands_result: object,
    ) -> None:
        if not getattr(hands_result, "multi_hand_landmarks", None):
            return
        if not getattr(face_result, "multi_face_landmarks", None):
            return

        face_landmarks = face_result.multi_face_landmarks[0].landmark
        nose = face_landmarks[1]
        mouth_left = face_landmarks[61]
        mouth_right = face_landmarks[291]
        face_points = np.array(
            [
                [nose.x, nose.y],
                [mouth_left.x, mouth_left.y],
                [mouth_right.x, mouth_right.y],
            ]
        )

        for hand in hands_result.multi_hand_landmarks:
            for point in hand.landmark:
                hand_point = np.array([point.x, point.y])
                distances = np.linalg.norm(face_points - hand_point, axis=1)
                if float(distances.min()) <= self.config.hand_face_distance_threshold:
                    features.hand_near_face = 1
                    return

    def _add_object_features(self, features: FrameFeatures, frame: np.ndarray) -> None:
        predict_confidence = min(
            self.config.yolo_confidence,
            self.config.phone_confidence,
            self.config.book_confidence,
            self.config.laptop_confidence,
        )
        result = self.yolo.predict(
            source=frame,
            conf=predict_confidence,
            verbose=False,
        )[0]
        names = result.names
        person_count = 0
        frame_area = max(float(frame.shape[0] * frame.shape[1]), 1.0)

        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = str(names[cls_id]).lower()
            confidence = float(box.conf[0])

            if class_name in self.config.person_classes:
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
                box_area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
                if (
                    confidence >= self.config.extra_person_confidence
                    and box_area_ratio >= self.config.extra_person_min_box_area_ratio
                ):
                    person_count += 1
            if class_name in self.config.phone_classes and confidence >= self.config.phone_confidence:
                features.phone_detected = 1
            if class_name in self.config.book_classes and confidence >= self.config.book_confidence:
                features.book_detected = 1
            if class_name in self.config.chit_classes and confidence >= self.config.chit_confidence:
                features.chit_detected = 1
            if class_name in self.config.laptop_classes and confidence >= self.config.laptop_confidence:
                features.laptop_detected = 1

        if person_count > 1:
            features.extra_person_detected = 1

    def _primary_reason(self, features: FrameFeatures) -> str:
        reason_map = [
            ("phone_detected", "phone detected"),
            ("book_detected", "book/copy detected"),
            ("chit_detected", "chit detected"),
            ("laptop_detected", "laptop detected"),
            ("extra_person_detected", "extra person detected"),
            ("face_missing", "face missing"),
            ("head_left", "head turned left"),
            ("head_right", "head turned right"),
            ("head_down", "head down"),
            ("head_up", "head up"),
            ("hand_near_face", "hand near face"),
            ("body_lean_left", "body leaning left"),
            ("body_lean_right", "body leaning right"),
        ]
        for field_name, reason in reason_map:
            if getattr(features, field_name) == 1:
                return reason
        return "normal"

    def _resolve_yolo_model_name(self) -> str:
        candidate = Path(self.config.yolo_model_name)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        if candidate.exists():
            return str(candidate)
        return self.config.yolo_fallback_model_name


def iter_dataset_videos(dataset_dir: str | Path) -> Iterable[tuple[Path, int]]:
    dataset_dir = Path(dataset_dir)
    label_dirs = [("normal", 0), ("suspicious", 1)]
    for folder_name, label in label_dirs:
        folder = dataset_dir / folder_name
        if not folder.exists():
            continue
        for video_path in sorted(folder.rglob("*")):
            if video_path.is_file() and video_path.suffix.lower() in VIDEO_EXTENSIONS:
                yield video_path, label


def validate_feature_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for row in rows:
        cleaned.append({column: row.get(column, 0 if column in FEATURE_COLUMNS else "") for column in CSV_COLUMNS})
    return cleaned
