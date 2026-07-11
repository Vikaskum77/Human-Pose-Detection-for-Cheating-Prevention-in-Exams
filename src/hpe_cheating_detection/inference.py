from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, SequenceConfig
from .feature_extractor import CheatingFeatureExtractor
from .sequence_data import build_sequences


SEVERE_REASON_KEYWORDS = ("phone", "book", "chit", "extra person")
BEHAVIORAL_DECISION_MIN_SEQUENCES = 2
BEHAVIORAL_DECISION_MIN_RATIO = 0.20
OBJECT_SCORE_MAX_DETECTIONS = 10
OBJECT_RULE_MIN_DETECTIONS = 3
PHONE_RULE_MIN_DETECTIONS = 1
PHONE_OBJECT_SCORE = 0.85
OBJECT_COLUMNS = {
    "phone_detected": "phone",
    "book_detected": "book/copy",
    "chit_detected": "chit",
    "laptop_detected": "laptop",
}


def sequence_status(row: dict[str, object]) -> str:
    return str(row.get("prediction", row.get("status", "normal"))).lower()


def sequence_reason(row: dict[str, object]) -> str:
    return str(row.get("reason", "")).lower()


def has_severe_reason(row: dict[str, object]) -> bool:
    reason = sequence_reason(row)
    object_detections = int(float(row.get("object_detections", 0) or 0))
    phone_detections = int(float(row.get("phone_detections", 0) or 0))
    object_rule_triggered = str(row.get("object_rule_triggered", "")).lower() == "true"
    return (
        object_rule_triggered
        or phone_detections >= PHONE_RULE_MIN_DETECTIONS
        or object_detections >= OBJECT_RULE_MIN_DETECTIONS
    ) or any(
        keyword in reason for keyword in SEVERE_REASON_KEYWORDS
    )


def score_from_detection_count(count: int) -> float:
    if count <= 0:
        return 0.0
    return min(1.0, count / OBJECT_SCORE_MAX_DETECTIONS)


def summarize_object_evidence(data: pd.DataFrame) -> dict[str, object]:
    """Count severe object evidence and create a count-based score."""

    counts: dict[str, int] = {}
    for column, label in OBJECT_COLUMNS.items():
        if column in data:
            counts[label] = int(pd.to_numeric(data[column], errors="coerce").fillna(0).sum())
        else:
            counts[label] = 0

    total = int(sum(counts.values()))
    phone_triggered = counts["phone"] >= PHONE_RULE_MIN_DETECTIONS
    count_triggered = total >= OBJECT_RULE_MIN_DETECTIONS
    object_rule_triggered = phone_triggered or count_triggered
    parts = [
        f"{label} detected {count} {'time' if count == 1 else 'times'}"
        for label, count in counts.items()
        if count > 0
    ]
    reason = "; ".join(parts) if parts else "normal"
    score = score_from_detection_count(total)
    if phone_triggered:
        score = max(score, PHONE_OBJECT_SCORE)

    return {
        "object_detections": total,
        "phone_detections": counts["phone"],
        "book_copy_detections": counts["book/copy"],
        "chit_detections": counts["chit"],
        "laptop_detections": counts["laptop"],
        "object_score": round(score, 4),
        "object_rule_min_detections": OBJECT_RULE_MIN_DETECTIONS,
        "phone_rule_min_detections": PHONE_RULE_MIN_DETECTIONS,
        "object_rule_triggered": object_rule_triggered,
        "object_reason": reason,
    }


def rule_evidence_score(window: pd.DataFrame, rule_triggered: bool = False) -> float:
    """Return a visible confidence score for rule-based behavioral evidence."""

    if window.empty:
        return 0.0

    scores: list[float] = []
    object_summary = summarize_object_evidence(window)
    scores.append(float(object_summary["object_score"]))

    for column in [
        "face_missing",
        "head_down",
        "hand_near_face",
        "body_lean_left",
        "body_lean_right",
        "extra_person_detected",
    ]:
        if column in window:
            scores.append(float(pd.to_numeric(window[column], errors="coerce").fillna(0).mean()))

    if "head_left" in window and "head_right" in window:
        side_stats = side_head_stats(window)
        scores.append(float(side_stats["side_ratio"]))
        scores.append(max(float(window["head_left"].mean()), float(window["head_right"].mean())))

    score = max(scores, default=0.0)
    if rule_triggered:
        score = max(score, 0.5)
    return round(min(1.0, score), 4)


def summarize_run_decision(
    rows: list[dict[str, object]],
    object_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    """Apply the final run-level rule after individual sequence decisions."""

    total_sequences = len(rows)
    suspicious_rows = [row for row in rows if sequence_status(row) == "suspicious"]
    severe_rows = [row for row in suspicious_rows if has_severe_reason(row)]
    behavioral_rows = [row for row in suspicious_rows if not has_severe_reason(row)]
    run_object_detections = int(float((object_summary or {}).get("object_detections", 0) or 0))
    run_phone_detections = int(float((object_summary or {}).get("phone_detections", 0) or 0))
    run_object_triggered = (
        bool((object_summary or {}).get("object_rule_triggered", False))
        or run_phone_detections >= PHONE_RULE_MIN_DETECTIONS
        or run_object_detections >= OBJECT_RULE_MIN_DETECTIONS
    )

    suspicious_count = len(suspicious_rows)
    severe_count = len(severe_rows)
    behavioral_count = len(behavioral_rows)
    behavioral_ratio = behavioral_count / total_sequences if total_sequences else 0.0
    severe_detected = severe_count > 0 or run_object_triggered
    behavioral_threshold_met = (
        behavioral_count >= BEHAVIORAL_DECISION_MIN_SEQUENCES
        or behavioral_ratio >= BEHAVIORAL_DECISION_MIN_RATIO
    )
    final_suspicious = severe_detected or behavioral_threshold_met

    if run_object_triggered:
        object_reason = str((object_summary or {}).get("object_reason", "object evidence detected"))
        threshold_reason = (
            f"minimum {PHONE_RULE_MIN_DETECTIONS} phone hit reached"
            if run_phone_detections >= PHONE_RULE_MIN_DETECTIONS
            else f"minimum {OBJECT_RULE_MIN_DETECTIONS} object hits reached"
        )
        decision_reason = (
            f"{object_reason} "
            f"({threshold_reason})"
        )
    elif severe_count > 0:
        decision_reason = "phone/book/extra person evidence detected"
    elif behavioral_threshold_met:
        decision_reason = (
            "behavioral suspicious evidence reached "
            f"{behavioral_count}/{total_sequences} sequences"
        )
    elif suspicious_count:
        decision_reason = (
            "behavioral suspicious evidence below final threshold "
            f"({behavioral_count}/{total_sequences} sequences)"
        )
    elif run_object_detections > 0:
        decision_reason = (
            "object evidence below final threshold "
            f"({run_object_detections}/{OBJECT_RULE_MIN_DETECTIONS} hits)"
        )
    else:
        decision_reason = "no suspicious sequences"

    return {
        "overall_status": "suspicious" if final_suspicious else "normal",
        "decision_rule": "phone_1_hit_or_object_3_hits_or_behavioral_2_sequences_or_20_percent",
        "decision_reason": decision_reason,
        "total_sequences": total_sequences,
        "suspicious_sequences": suspicious_count,
        "severe_suspicious_sequences": severe_count,
        "behavioral_suspicious_sequences": behavioral_count,
        "behavioral_suspicious_ratio": round(behavioral_ratio, 4),
        "behavioral_min_sequences": BEHAVIORAL_DECISION_MIN_SEQUENCES,
        "behavioral_min_ratio": BEHAVIORAL_DECISION_MIN_RATIO,
        "object_rule_min_detections": OBJECT_RULE_MIN_DETECTIONS,
        "phone_rule_min_detections": PHONE_RULE_MIN_DETECTIONS,
        "object_rule_triggered": run_object_triggered,
    }


def behavior_percentages(rows: list[dict[str, object]]) -> dict[str, float]:
    total_sequences = len(rows)
    if not total_sequences:
        return {
            "normal_behavior_percentage": 0.0,
            "suspicious_behavior_percentage": 0.0,
        }

    suspicious_count = sum(1 for row in rows if sequence_status(row) == "suspicious")
    normal_count = total_sequences - suspicious_count
    return {
        "normal_behavior_percentage": round((normal_count / total_sequences) * 100, 2),
        "suspicious_behavior_percentage": round((suspicious_count / total_sequences) * 100, 2),
    }


def predict_video(
    video_path: str | Path,
    model_path: str | Path,
    sequence_config: SequenceConfig | None = None,
    output_csv: str | Path | None = None,
    use_yolo: bool = True,
    frame_stride: int | None = None,
) -> dict[str, object]:
    from tensorflow.keras.models import load_model

    sequence_config = sequence_config or SequenceConfig()
    frame_stride = frame_stride or load_model_frame_stride(model_path)
    feature_columns = load_model_feature_columns(model_path)
    extractor = CheatingFeatureExtractor(use_yolo=use_yolo)
    try:
        rows = extractor.extract_video(video_path, label=0, frame_stride=frame_stride)
    finally:
        extractor.close()

    frame_df = pd.DataFrame(rows)
    if frame_df.empty:
        raise ValueError("No frames were processed from the input video.")

    x, _, metadata = build_sequences(frame_df, sequence_config, feature_columns=feature_columns)
    model = load_model(model_path, compile=False)
    probabilities = np.asarray(model(x, training=False)).reshape(-1)
    raw_predictions = (probabilities >= sequence_config.suspicious_threshold).astype("int32")

    sequence_rows: list[dict[str, object]] = []
    for idx, meta in metadata.iterrows():
        start_frame = int(meta["start_frame"])
        end_frame = int(meta["end_frame"])
        window = frame_df[
            (frame_df["frame_no"] >= start_frame)
            & (frame_df["frame_no"] <= end_frame)
        ]
        rule_triggered, rule_reason = infer_sequence_rule(window)
        model_probability = float(probabilities[idx])
        object_evidence = summarize_object_evidence(window)
        object_score = float(object_evidence["object_score"])
        rule_score = rule_evidence_score(window, rule_triggered)
        model_supported, model_support_reason = infer_model_support(window)
        raw_model_prediction = int(raw_predictions[idx])
        model_prediction = int(raw_model_prediction and model_supported)
        prediction = int(model_prediction or rule_triggered)
        reason = rule_reason if rule_triggered else model_support_reason if model_prediction else "normal"
        suspicious_probability = max(
            object_score,
            rule_score if rule_triggered else 0.0,
            model_probability if prediction else 0.0,
        )
        sequence_rows.append(
            {
                "video_name": meta["video_name"],
                "start_time": round(float(meta["start_time"]), 2),
                "end_time": round(float(meta["end_time"]), 2),
                "suspicious_probability": round(suspicious_probability, 4),
                "model_probability": round(model_probability, 4),
                "prediction": "suspicious" if prediction else "normal",
                "model_prediction": "suspicious" if raw_model_prediction else "normal",
                "model_supported": bool(model_supported),
                "rule_triggered": bool(rule_triggered),
                "reason": reason,
                **object_evidence,
            }
        )

    sequence_df = pd.DataFrame(sequence_rows)
    if output_csv:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        sequence_df.to_csv(output_csv, index=False)

    object_summary = summarize_object_evidence(frame_df)
    sequence_score = max(
        [float(row.get("suspicious_probability", 0.0) or 0.0) for row in sequence_rows],
        default=0.0,
    )
    overall_score = max(sequence_score, float(object_summary["object_score"]))
    model_suspicious_count = int(
        sum(1 for row in sequence_rows if row["model_prediction"] == "suspicious")
    )
    suspicious_count = sum(
        1 for row in sequence_rows if row["prediction"] == "suspicious"
    )
    top_reasons = Counter(
        row["reason"] for row in sequence_rows if row["reason"] != "normal"
    ).most_common(5)
    decision = summarize_run_decision(sequence_rows, object_summary)
    percentages = behavior_percentages(sequence_rows)

    return {
        "video_path": str(video_path),
        "overall_status": decision["overall_status"],
        "max_suspicious_probability": round(overall_score, 4),
        "suspicious_sequences": suspicious_count,
        "severe_suspicious_sequences": decision["severe_suspicious_sequences"],
        "behavioral_suspicious_sequences": decision["behavioral_suspicious_sequences"],
        "behavioral_suspicious_ratio": decision["behavioral_suspicious_ratio"],
        **percentages,
        **object_summary,
        "decision_rule": decision["decision_rule"],
        "decision_reason": decision["decision_reason"],
        "model_suspicious_sequences": model_suspicious_count,
        "total_sequences": int(len(sequence_rows)),
        "top_reasons": top_reasons,
        "sequence_predictions": sequence_rows,
        "feature_columns": feature_columns,
        "frame_stride": frame_stride,
    }


def load_model_frame_stride(model_path: str | Path) -> int:
    metadata_path = Path(model_path).with_suffix(".metadata.json")
    if not metadata_path.exists():
        return 1

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 1

    frame_stride = metadata.get("feature_frame_stride", 1)
    try:
        return max(1, int(frame_stride))
    except (TypeError, ValueError):
        return 1


def load_model_feature_columns(model_path: str | Path) -> list[str]:
    metadata_path = Path(model_path).with_suffix(".metadata.json")
    if not metadata_path.exists():
        return FEATURE_COLUMNS

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return FEATURE_COLUMNS

    feature_columns = metadata.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        return FEATURE_COLUMNS
    return [str(column) for column in feature_columns]


def infer_sequence_reason(window: pd.DataFrame) -> str:
    """Create a human-readable reason from frame features inside one sequence."""

    return infer_sequence_rule(window)[1]


def infer_sequence_rule(window: pd.DataFrame) -> tuple[bool, str]:
    """Return whether frame-level evidence strongly indicates suspicious behavior."""

    if window.empty:
        return False, "normal"

    object_evidence = summarize_object_evidence(window)
    if bool(object_evidence["object_rule_triggered"]):
        return True, str(object_evidence["object_reason"])

    extra_person_frames = int(window["extra_person_detected"].sum())
    extra_person_required_frames = max(3, int(len(window) * 0.20))
    if extra_person_frames >= extra_person_required_frames:
        return True, "extra person detected"
    if window["face_missing"].mean() >= 0.60:
        return True, "face missing for long duration"
    if window["head_down"].mean() >= 0.55:
        return True, "continuous looking down"
    if window["hand_near_face"].mean() >= 0.55:
        return True, "repeated hand near face"

    side_stats = side_head_stats(window)
    if (
        side_stats["side_ratio"] >= 0.45
        and side_stats["switches"] >= 2
        and side_stats["side_frames"] >= max(8, int(len(window) * 0.40))
    ):
        return True, "repeated side head movement"
    if max(float(window["head_left"].mean()), float(window["head_right"].mean())) >= 0.65:
        return True, "continuous looking to side"

    if window["body_lean_left"].mean() >= 0.55:
        return True, "body leaning left repeatedly"
    if window["body_lean_right"].mean() >= 0.55:
        return True, "body leaning right repeatedly"

    primary_reasons = window["primary_reason"].tolist() if "primary_reason" in window else []
    reasons = [
        reason
        for reason in primary_reasons
        if reason and reason != "normal"
    ]
    if extra_person_frames < extra_person_required_frames:
        reasons = [reason for reason in reasons if reason != "extra person detected"]
    if reasons:
        return False, Counter(reasons).most_common(1)[0][0]
    return False, "normal"


def side_head_stats(window: pd.DataFrame) -> dict[str, float | int]:
    """Summarize sustained side-looking while ignoring one-frame jitter."""

    left_values = window["head_left"].astype("int32").tolist()
    right_values = window["head_right"].astype("int32").tolist()
    directions: list[str] = []
    for left, right in zip(left_values, right_values):
        if left and not right:
            directions.append("left")
        elif right and not left:
            directions.append("right")
        else:
            directions.append("")

    side_frames = sum(1 for direction in directions if direction)
    compact: list[str] = []
    for direction in directions:
        if not direction:
            continue
        if not compact or compact[-1] != direction:
            compact.append(direction)

    switches = max(0, len(compact) - 1)
    total_frames = max(1, len(window))
    return {
        "side_frames": side_frames,
        "side_ratio": side_frames / total_frames,
        "switches": switches,
    }


def infer_model_support(window: pd.DataFrame) -> tuple[bool, str]:
    """Gate model-only suspicious predictions with repeated frame evidence."""

    if window.empty:
        return False, "normal"

    rule_triggered, rule_reason = infer_sequence_rule(window)
    if rule_triggered:
        return True, rule_reason

    object_evidence = summarize_object_evidence(window)
    if bool(object_evidence["object_rule_triggered"]):
        return True, str(object_evidence["object_reason"])

    if window["extra_person_detected"].mean() >= 0.15:
        return True, "extra person detected"
    if window["face_missing"].mean() >= 0.45:
        return True, "face missing for long duration"
    if window["head_down"].mean() >= 0.40:
        return True, "continuous looking down"
    if window["hand_near_face"].mean() >= 0.40:
        return True, "repeated hand near face"

    side_stats = side_head_stats(window)
    if side_stats["side_ratio"] >= 0.40 and (
        side_stats["switches"] >= 2
        or max(float(window["head_left"].mean()), float(window["head_right"].mean())) >= 0.50
    ):
        return True, "repeated side head movement"

    if window["body_lean_left"].mean() >= 0.40:
        return True, "body leaning left repeatedly"
    if window["body_lean_right"].mean() >= 0.40:
        return True, "body leaning right repeatedly"

    return False, "normal"
