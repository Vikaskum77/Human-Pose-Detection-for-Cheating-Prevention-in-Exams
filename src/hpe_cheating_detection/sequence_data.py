from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, SequenceConfig


def load_feature_csv(
    path: str | Path,
    feature_columns: list[str] | None = None,
    fill_missing_features: bool = False,
) -> pd.DataFrame:
    feature_columns = feature_columns or FEATURE_COLUMNS
    df = pd.read_csv(path)
    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        if not fill_missing_features:
            raise ValueError(f"Feature CSV is missing columns: {missing}")
        for column in missing:
            df[column] = 0.0
    if "video_name" not in df.columns or "label" not in df.columns:
        raise ValueError("Feature CSV must contain video_name and label columns.")
    return df


def build_sequences(
    df: pd.DataFrame,
    config: SequenceConfig | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    config = config or SequenceConfig()
    feature_columns = feature_columns or FEATURE_COLUMNS
    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        for column in missing:
            df[column] = 0.0

    sequences: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict[str, object]] = []

    for video_name, video_df in df.groupby("video_name", sort=False):
        video_df = video_df.sort_values("frame_no").reset_index(drop=True)
        feature_values = video_df[feature_columns].astype("float32").to_numpy()
        label_values = video_df["label"].astype("int32").to_numpy()

        if len(feature_values) < config.sequence_length:
            continue

        for start in range(0, len(feature_values) - config.sequence_length + 1, config.sequence_stride):
            end = start + config.sequence_length
            window = feature_values[start:end]
            window_labels = label_values[start:end]
            label = int(round(float(window_labels.mean())))
            start_row = video_df.iloc[start]
            end_row = video_df.iloc[end - 1]

            sequences.append(window)
            labels.append(label)
            metadata.append(
                {
                    "video_name": video_name,
                    "start_frame": int(start_row["frame_no"]),
                    "end_frame": int(end_row["frame_no"]),
                    "start_time": float(start_row["timestamp_sec"]),
                    "end_time": float(end_row["timestamp_sec"]),
                    "label": label,
                }
            )

    if not sequences:
        raise ValueError(
            "No sequences were created. Add more frames/videos or reduce sequence_length."
        )

    return np.stack(sequences), np.array(labels, dtype="int32"), pd.DataFrame(metadata)


def split_by_video(
    metadata: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    video_labels = metadata.groupby("video_name")["label"].max().reset_index()
    videos = video_labels["video_name"].to_numpy()
    labels = video_labels["label"].to_numpy()

    stratify = labels if len(set(labels.tolist())) > 1 and min(np.bincount(labels)) >= 2 else None
    train_videos, test_videos = train_test_split(
        videos,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    train_mask = metadata["video_name"].isin(train_videos).to_numpy()
    test_mask = metadata["video_name"].isin(test_videos).to_numpy()
    return train_mask, test_mask
