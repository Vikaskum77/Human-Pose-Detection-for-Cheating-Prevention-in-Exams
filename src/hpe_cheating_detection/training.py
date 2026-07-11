from __future__ import annotations

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, SequenceConfig
from .sequence_data import build_sequences, load_feature_csv, split_by_video


def build_bilstm_model(sequence_length: int, num_features: int, lstm_units: int = 64):
    from tensorflow.keras import Input
    from tensorflow.keras.layers import Bidirectional, Dense, Dropout, LSTM
    from tensorflow.keras.losses import BinaryFocalCrossentropy
    from tensorflow.keras.models import Sequential

    focal_loss = BinaryFocalCrossentropy(
        apply_class_balancing=True,
        alpha=0.65,
        gamma=2.0,
    )
    model = Sequential(
        [
            Input(shape=(sequence_length, num_features)),
            Bidirectional(LSTM(lstm_units)),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=focal_loss,
        metrics=["accuracy"],
    )
    return model


def infer_frame_stride(df: pd.DataFrame) -> int:
    """Infer the sampled frame interval stored in a feature CSV."""

    strides: list[int] = []
    for _, video_df in df.groupby("video_name", sort=False):
        diffs = video_df.sort_values("frame_no")["frame_no"].diff().dropna()
        positive_diffs = diffs[diffs > 0]
        if not positive_diffs.empty:
            strides.extend(int(value) for value in positive_diffs.round().tolist())

    if not strides:
        return 1
    return int(round(float(np.median(strides))))


def train_from_feature_csv(
    feature_csv: str | Path,
    model_path: str | Path,
    sequence_config: SequenceConfig | None = None,
    epochs: int = 20,
    batch_size: int = 16,
    test_size: float = 0.2,
    lstm_units: int = 64,
) -> dict[str, object]:
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    sequence_config = sequence_config or SequenceConfig()
    feature_columns = FEATURE_COLUMNS
    df = load_feature_csv(feature_csv, feature_columns=feature_columns)
    x, y, metadata = build_sequences(df, sequence_config, feature_columns=feature_columns)
    feature_frame_stride = infer_frame_stride(df)

    if len(set(y.tolist())) < 2:
        raise ValueError("Training needs both normal and suspicious sequences.")

    train_mask, test_mask = split_by_video(metadata, test_size=test_size)
    x_train, y_train = x[train_mask], y[train_mask]
    x_test, y_test = x[test_mask], y[test_mask]
    train_videos = sorted(metadata.loc[train_mask, "video_name"].unique().tolist())
    test_videos = sorted(metadata.loc[test_mask, "video_name"].unique().tolist())

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_bilstm_model(sequence_config.sequence_length, len(feature_columns), lstm_units=lstm_units)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    model.save(model_path)

    probabilities = model.predict(x_test, verbose=0).reshape(-1)
    threshold_metrics = evaluate_thresholds(y_test, probabilities)
    best_threshold_metrics = select_best_threshold(threshold_metrics)
    tuned_threshold = float(best_threshold_metrics["threshold"])
    predictions = (probabilities >= tuned_threshold).astype("int32")

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions).tolist()

    metadata_path = model_path.with_suffix(".metadata.json")
    metadata_payload = {
        "sequence_length": sequence_config.sequence_length,
        "sequence_stride": sequence_config.sequence_stride,
        "requested_suspicious_threshold": sequence_config.suspicious_threshold,
        "suspicious_threshold": tuned_threshold,
        "threshold_tuning_metric": "f2",
        "threshold_tuning_beta": 2.0,
        "best_threshold_metrics": best_threshold_metrics,
        "loss": {
            "name": "BinaryFocalCrossentropy",
            "apply_class_balancing": True,
            "alpha": 0.65,
            "gamma": 2.0,
        },
        "feature_schema_version": "pose_landmark_motion_v1",
        "feature_frame_stride": feature_frame_stride,
        "feature_columns": feature_columns,
        "model_architecture": {
            "type": "Bi-LSTM",
            "lstm_units_per_direction": lstm_units,
            "bidirectional_output_features": lstm_units * 2,
            "dense_units": 32,
        },
        "feature_csv": str(feature_csv),
        "total_sequences": int(len(x)),
        "train_sequences": int(len(x_train)),
        "test_sequences": int(len(x_test)),
        "train_videos": train_videos,
        "test_videos": test_videos,
        "epochs_ran": len(history.history.get("loss", [])),
        "threshold_metrics": threshold_metrics,
        "classification_report": report,
        "confusion_matrix": matrix,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return metadata_payload


def evaluate_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: tuple[float, ...] | None = None,
    beta: float = 2.0,
) -> list[dict[str, object]]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        fbeta_score,
        precision_recall_fscore_support,
    )

    if thresholds is None:
        thresholds = tuple(round(float(value), 2) for value in np.arange(0.01, 1.0, 0.01))

    metrics: list[dict[str, object]] = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype("int32")
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            predictions,
            average="binary",
            zero_division=0,
        )
        metrics.append(
            {
                "threshold": threshold,
                "accuracy": float(accuracy_score(y_true, predictions)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "f2": float(fbeta_score(y_true, predictions, beta=beta, zero_division=0)),
                "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
            }
        )
    return metrics


def select_best_threshold(threshold_metrics: list[dict[str, object]]) -> dict[str, object]:
    if not threshold_metrics:
        raise ValueError("No threshold metrics were calculated.")

    return max(
        threshold_metrics,
        key=lambda row: (
            float(row["f2"]),
            float(row["recall"]),
            float(row["precision"]),
            float(row["accuracy"]),
            -abs(float(row["threshold"]) - 0.50),
        ),
    )
