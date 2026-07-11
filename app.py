from __future__ import annotations

from collections import deque
from datetime import datetime
from html import escape
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hpe_cheating_detection.config import FEATURE_COLUMNS, SequenceConfig
from hpe_cheating_detection.feature_extractor import CheatingFeatureExtractor
from hpe_cheating_detection.inference import (
    infer_model_support,
    infer_sequence_rule,
    load_model_feature_columns,
    predict_video,
    rule_evidence_score,
    behavior_percentages,
    summarize_run_decision,
    summarize_object_evidence,
)


DEFAULT_MODEL_NAME = "cheating_bilstm_20260516_180325_all_videos.keras"
MODEL_PATH = ROOT / "models" / DEFAULT_MODEL_NAME
METADATA_PATH = MODEL_PATH.with_suffix(".metadata.json")
PREDICTION_RUNS_DIR = ROOT / "outputs" / "predictions" / "runs"
FRONTEND_DIST = ROOT / "frontend" / "dist"


app = FastAPI(title="Exam Cheating Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5000",
        "http://localhost:5000",
        "http://127.0.0.1:5001",
        "http://localhost:5001",
    ],
    allow_origin_regex=r"http://(127\.0\.0\.1|localhost):(500[01]|517[0-9])",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


def clean_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)
    return cleaned.strip("_") or "run"


def load_model_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def default_settings() -> dict[str, Any]:
    metadata = load_model_metadata()
    return {
        "sequence_length": int(metadata.get("sequence_length", 30)),
        "sequence_stride": int(metadata.get("sequence_stride", 15)),
        "frame_stride": int(metadata.get("feature_frame_stride", 1)),
        "suspicious_threshold": float(metadata.get("suspicious_threshold", 0.50)),
        "use_yolo": True,
    }


def actual_label_from_value(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized in {"unknown", "none", "null", ""}:
        return None
    if normalized not in {"normal", "suspicious"}:
        raise HTTPException(status_code=400, detail="actual_label must be unknown, normal, or suspicious.")
    return normalized


def label_to_int(label: str) -> int:
    return 1 if label == "suspicious" else 0


def prediction_status(row: dict[str, Any]) -> str:
    return str(row.get("prediction", row.get("status", "normal"))).lower()


def evaluate_sequence_predictions(
    rows: list[dict[str, Any]],
    actual_label: str | None,
) -> dict[str, Any] | None:
    if actual_label is None or not rows:
        return None

    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    actual_value = label_to_int(actual_label)
    predicted_values = [
        1 if prediction_status(row) == "suspicious" else 0
        for row in rows
    ]
    actual_values = [actual_value] * len(predicted_values)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual_values,
        predicted_values,
        average="binary",
        zero_division=0,
    )
    matrix = confusion_matrix(actual_values, predicted_values, labels=[0, 1]).tolist()

    return {
        "actual_label": actual_label,
        "labels": ["normal", "suspicious"],
        "total_sequences": len(predicted_values),
        "accuracy": float(accuracy_score(actual_values, predicted_values)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix,
        "normal_predictions": int(predicted_values.count(0)),
        "suspicious_predictions": int(predicted_values.count(1)),
    }


def metrics_dataframe(evaluation: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "accuracy", "value": float(evaluation["accuracy"])},
            {"metric": "precision", "value": float(evaluation["precision"])},
            {"metric": "recall", "value": float(evaluation["recall"])},
            {"metric": "f1", "value": float(evaluation["f1"])},
        ]
    )


def confusion_matrix_dataframe(evaluation: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        evaluation["confusion_matrix"],
        index=["Actual normal", "Actual suspicious"],
        columns=["Predicted normal", "Predicted suspicious"],
    )


def prediction_counts_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    statuses = [prediction_status(row) for row in rows]
    counts = pd.Series(statuses).value_counts().reindex(["normal", "suspicious"], fill_value=0)
    return counts.rename_axis("prediction").reset_index(name="count")


def svg_text(value: Any) -> str:
    return escape(str(value), quote=True)


def write_svg(path: Path, title: str, body: str, width: int = 820, height: int = 360) -> None:
    content = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{svg_text(title)}">
  <rect width="{width}" height="{height}" rx="14" fill="#f8fbff"/>
  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="13" fill="none" stroke="#c9d9ea"/>
  <text x="28" y="38" fill="#0f172a" font-family="Arial, sans-serif" font-size="22" font-weight="700">{svg_text(title)}</text>
  {body}
</svg>
"""
    path.write_text(content, encoding="utf-8")


def bar_chart_svg(
    path: Path,
    title: str,
    values: list[tuple[str, float]],
    colors: list[str],
    *,
    value_suffix: str = "",
    maximum: float | None = None,
) -> None:
    width = 820
    row_gap = 52
    height = max(240, 92 + (len(values) or 1) * row_gap)
    label_x = 28
    bar_x = 205
    bar_width = width - bar_x - 120
    max_value = float(maximum if maximum is not None else max([value for _, value in values], default=1.0))
    max_value = max(max_value, 1.0)
    rows = []

    if not values:
        rows.append('<text x="28" y="105" fill="#64748b" font-family="Arial, sans-serif" font-size="15">No chart data was available.</text>')
    for index, (label, value) in enumerate(values):
        y = 84 + index * row_gap
        safe_value = max(0.0, float(value or 0.0))
        fill = colors[index % len(colors)]
        current_width = min(bar_width, (safe_value / max_value) * bar_width)
        value_label = f"{safe_value:.1f}{value_suffix}" if value_suffix else f"{safe_value:.0f}"
        rows.append(
            f'<text x="{label_x}" y="{y + 20}" fill="#334155" font-family="Arial, sans-serif" font-size="14" font-weight="700">{svg_text(label)}</text>'
            f'<rect x="{bar_x}" y="{y}" width="{bar_width}" height="28" rx="8" fill="#e6eef6"/>'
            f'<rect x="{bar_x}" y="{y}" width="{current_width:.1f}" height="28" rx="8" fill="{fill}"/>'
            f'<text x="{bar_x + bar_width + 14}" y="{y + 20}" fill="#0f172a" font-family="Arial, sans-serif" font-size="14" font-weight="700">{svg_text(value_label)}</text>'
        )

    write_svg(path, title, "\n  ".join(rows), width=width, height=height)


def probability_timeline_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    width = 920
    height = 340
    left = 54
    top = 70
    chart_width = width - 92
    chart_height = 210
    points: list[str] = []
    markers: list[str] = []
    data = [
        (
            float(row.get("suspicious_probability", row.get("probability", 0.0)) or 0.0),
            prediction_status(row),
        )
        for row in rows
    ]

    if data:
        denom = max(1, len(data) - 1)
        for index, (probability, status) in enumerate(data):
            safe_probability = max(0.0, min(1.0, probability))
            x = left + (index / denom) * chart_width
            y = top + (1.0 - safe_probability) * chart_height
            points.append(f"{x:.1f},{y:.1f}")
            color = "#dc2626" if status == "suspicious" else "#16a34a"
            markers.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')

    path_data = " ".join(points)
    polyline = f'<polyline points="{path_data}" fill="none" stroke="#2563eb" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>' if points else ""
    body = f"""
  <rect x="{left}" y="{top}" width="{chart_width}" height="{chart_height}" rx="10" fill="#eef6ff" stroke="#c9d9ea"/>
  <line x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" y2="{top + chart_height}" stroke="#94a3b8"/>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_height}" stroke="#94a3b8"/>
  <text x="18" y="{top + 8}" fill="#64748b" font-family="Arial, sans-serif" font-size="12">100%</text>
  <text x="25" y="{top + chart_height}" fill="#64748b" font-family="Arial, sans-serif" font-size="12">0%</text>
  {polyline}
  {"".join(markers) if markers else '<text x="74" y="175" fill="#64748b" font-family="Arial, sans-serif" font-size="15">No sequence probabilities were saved.</text>'}
  <text x="{left}" y="{height - 28}" fill="#64748b" font-family="Arial, sans-serif" font-size="13">Green points are normal sequences; red points are suspicious sequences.</text>
"""
    write_svg(path, "Suspicious Probability Timeline", body, width=width, height=height)


def confusion_matrix_svg(path: Path, evaluation: dict[str, Any]) -> None:
    matrix = evaluation.get("confusion_matrix", [[0, 0], [0, 0]])
    values = [
        int(matrix[0][0] if len(matrix) > 0 and len(matrix[0]) > 0 else 0),
        int(matrix[0][1] if len(matrix) > 0 and len(matrix[0]) > 1 else 0),
        int(matrix[1][0] if len(matrix) > 1 and len(matrix[1]) > 0 else 0),
        int(matrix[1][1] if len(matrix) > 1 and len(matrix[1]) > 1 else 0),
    ]
    max_value = max(values + [1])
    labels = [
        ("Actual normal", "Predicted normal", values[0], 0, 0),
        ("Actual normal", "Predicted suspicious", values[1], 1, 0),
        ("Actual suspicious", "Predicted normal", values[2], 0, 1),
        ("Actual suspicious", "Predicted suspicious", values[3], 1, 1),
    ]
    cell = 118
    start_x = 250
    start_y = 92
    cells = []
    for _, _, value, col, row in labels:
        opacity = 0.16 + 0.74 * (value / max_value)
        x = start_x + col * cell
        y = start_y + row * cell
        cells.append(
            f'<rect x="{x}" y="{y}" width="{cell - 8}" height="{cell - 8}" rx="12" fill="#2563eb" fill-opacity="{opacity:.2f}"/>'
            f'<text x="{x + 55}" y="{y + 66}" text-anchor="middle" fill="#0f172a" font-family="Arial, sans-serif" font-size="30" font-weight="800">{value}</text>'
        )
    body = f"""
  <text x="{start_x + 55}" y="76" text-anchor="middle" fill="#334155" font-family="Arial, sans-serif" font-size="13" font-weight="700">Predicted normal</text>
  <text x="{start_x + cell + 55}" y="76" text-anchor="middle" fill="#334155" font-family="Arial, sans-serif" font-size="13" font-weight="700">Predicted suspicious</text>
  <text x="48" y="{start_y + 58}" fill="#334155" font-family="Arial, sans-serif" font-size="13" font-weight="700">Actual normal</text>
  <text x="48" y="{start_y + cell + 58}" fill="#334155" font-family="Arial, sans-serif" font-size="13" font-weight="700">Actual suspicious</text>
  {"".join(cells)}
  <text x="28" y="330" fill="#64748b" font-family="Arial, sans-serif" font-size="13">Ground truth: {svg_text(evaluation.get("actual_label", ""))} | Accuracy: {float(evaluation.get("accuracy", 0.0)) * 100:.1f}%</text>
"""
    write_svg(path, "Confusion Matrix", body, width=620, height=360)


def save_run_charts(
    run_dir: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    evaluation: dict[str, Any] | None,
) -> dict[str, str]:
    files: dict[str, str] = {}
    counts = prediction_counts_dataframe(rows) if rows else pd.DataFrame(columns=["prediction", "count"])
    count_values = [(str(row["prediction"]).title(), float(row["count"])) for _, row in counts.iterrows()]

    distribution_path = run_dir / "chart_prediction_distribution.svg"
    bar_chart_svg(
        distribution_path,
        "Prediction Distribution",
        count_values,
        ["#16a34a", "#dc2626"],
    )
    files["chart_prediction_distribution_svg"] = str(distribution_path)

    behavior_path = run_dir / "chart_behavior_mix.svg"
    behavior_values = [
        ("Normal behavior", float(summary.get("normal_behavior_percentage", 0.0) or 0.0)),
        ("Suspicious behavior", float(summary.get("suspicious_behavior_percentage", 0.0) or 0.0)),
    ]
    bar_chart_svg(
        behavior_path,
        "Behavior Mix",
        behavior_values,
        ["#14b8a6", "#f97316"],
        value_suffix="%",
        maximum=100.0,
    )
    files["chart_behavior_mix_svg"] = str(behavior_path)

    objects_path = run_dir / "chart_object_evidence.svg"
    object_values = [
        ("Phone", float(summary.get("phone_detections", 0) or 0)),
        ("Book/copy", float(summary.get("book_copy_detections", 0) or 0)),
        ("Chit", float(summary.get("chit_detections", 0) or 0)),
        ("Laptop", float(summary.get("laptop_detections", 0) or 0)),
        ("All object hits", float(summary.get("object_detections", 0) or 0)),
    ]
    bar_chart_svg(
        objects_path,
        "Object Evidence",
        object_values,
        ["#2563eb", "#f59e0b", "#ec4899", "#8b5cf6", "#0f766e"],
    )
    files["chart_object_evidence_svg"] = str(objects_path)

    timeline_path = run_dir / "chart_probability_timeline.svg"
    probability_timeline_svg(timeline_path, rows)
    files["chart_probability_timeline_svg"] = str(timeline_path)

    if evaluation is not None:
        metrics_path = run_dir / "chart_evaluation_metrics.svg"
        metric_values = [
            ("Accuracy", float(evaluation.get("accuracy", 0.0) or 0.0) * 100.0),
            ("Precision", float(evaluation.get("precision", 0.0) or 0.0) * 100.0),
            ("Recall", float(evaluation.get("recall", 0.0) or 0.0) * 100.0),
            ("F1", float(evaluation.get("f1", 0.0) or 0.0) * 100.0),
        ]
        bar_chart_svg(
            metrics_path,
            "Evaluation Metrics",
            metric_values,
            ["#2563eb", "#14b8a6", "#f59e0b", "#ec4899"],
            value_suffix="%",
            maximum=100.0,
        )
        files["chart_evaluation_metrics_svg"] = str(metrics_path)

        matrix_path = run_dir / "chart_confusion_matrix.svg"
        confusion_matrix_svg(matrix_path, evaluation)
        files["chart_confusion_matrix_svg"] = str(matrix_path)

    return files


def html_bar(label: str, value: float, maximum: float, color: str) -> str:
    width = 0 if maximum <= 0 else min(100, max(0, (value / maximum) * 100))
    return (
        f'<div class="bar-row"><span>{escape(label)}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%; background:{color};"></div></div>'
        f"<strong>{value:.2f}</strong></div>"
    )


def build_html_report(
    rows: list[dict[str, Any]],
    summary_payload: dict[str, Any],
) -> str:
    evaluation = summary_payload.get("evaluation")
    summary = summary_payload.get("summary", {})
    settings = summary_payload.get("settings", {})
    files = summary_payload.get("files", {})
    counts = prediction_counts_dataframe(rows) if rows else pd.DataFrame(columns=["prediction", "count"])
    max_count = max(counts["count"].tolist(), default=1)

    count_bars = "\n".join(
        html_bar(
            str(row["prediction"]),
            float(row["count"]),
            float(max_count),
            "#15803d" if row["prediction"] == "normal" else "#b91c1c",
        )
        for _, row in counts.iterrows()
    )

    metrics_html = "<p>Actual label was not selected, so evaluation metrics were not calculated.</p>"
    matrix_html = ""
    if isinstance(evaluation, dict):
        metrics_html = "\n".join(
            html_bar(row["metric"], float(row["value"]), 1.0, "#2563eb")
            for _, row in metrics_dataframe(evaluation).iterrows()
        )
        matrix_df = confusion_matrix_dataframe(evaluation)
        max_matrix = max([int(value) for value in matrix_df.to_numpy().flatten()], default=1)
        matrix_rows = []
        for actual_name, values in matrix_df.iterrows():
            cells = [f"<th>{escape(str(actual_name))}</th>"]
            for value in values:
                alpha = 0.10 + (0.72 * (float(value) / max_matrix if max_matrix else 0))
                cells.append(
                    f'<td style="background:rgba(37,99,235,{alpha:.2f});">{int(value)}</td>'
                )
            matrix_rows.append("<tr>" + "".join(cells) + "</tr>")
        matrix_html = (
            "<table><tr><th></th><th>Predicted normal</th><th>Predicted suspicious</th></tr>"
            + "".join(matrix_rows)
            + "</table>"
        )

    timeline_blocks = []
    for index, row in enumerate(rows):
        status = prediction_status(row)
        probability = float(row.get("suspicious_probability", row.get("probability", 0.0)))
        height = 18 + int(probability * 72)
        title = (
            f"Sequence {row.get('sequence', index + 1)} | "
            f"{status} | probability {probability:.2f} | {row.get('reason', '')}"
        )
        timeline_blocks.append(
            f'<span class="tick {escape(status)}" title="{escape(title)}" style="height:{height}px"></span>'
        )
    timeline_html = "\n".join(timeline_blocks) or "<p>No sequence rows were saved.</p>"

    summary_items = "\n".join(
        f"<li><strong>{escape(str(key))}:</strong> {escape(str(value))}</li>"
        for key, value in summary.items()
    )
    setting_items = "\n".join(
        f"<li><strong>{escape(str(key))}:</strong> {escape(str(value))}</li>"
        for key, value in settings.items()
    )
    chart_items = ""
    if isinstance(files, dict):
        for key, value in files.items():
            if not key.startswith("chart_") or not key.endswith("_svg"):
                continue
            label = key.replace("chart_", "").replace("_svg", "").replace("_", " ").title()
            chart_items += (
                f'<figure><img src="{escape(Path(str(value)).name)}" alt="{escape(label)}">'
                f"<figcaption>{escape(label)}</figcaption></figure>"
            )
    charts_html = chart_items or "<p>No saved chart artifacts were generated.</p>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Cheating Detection Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #111827; }}
    h1, h2 {{ margin-bottom: 8px; }}
    section {{ margin: 24px 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 18px; }}
    .panel {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; }}
    .bar-row {{ display: grid; grid-template-columns: 112px 1fr 60px; align-items: center; gap: 10px; margin: 10px 0; }}
    .bar-track {{ height: 18px; background: #e5e7eb; border-radius: 4px; overflow: hidden; }}
    .bar-fill {{ height: 100%; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #d1d5db; padding: 10px; text-align: center; }}
    th {{ background: #f3f4f6; }}
    .timeline {{ min-height: 100px; display: flex; align-items: end; gap: 3px; border-bottom: 1px solid #9ca3af; padding-top: 12px; overflow-x: auto; }}
    .tick {{ display: inline-block; width: 12px; min-width: 12px; border-radius: 3px 3px 0 0; }}
    .tick.normal {{ background: #15803d; }}
    .tick.suspicious {{ background: #b91c1c; }}
    .meta {{ color: #4b5563; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
    figure {{ margin: 0; }}
    img {{ border: 1px solid #d1d5db; border-radius: 8px; max-width: 100%; }}
    figcaption {{ color: #4b5563; font-size: 13px; margin-top: 6px; }}
  </style>
</head>
<body>
  <h1>Exam Cheating Detection Report</h1>
  <p class="meta">Created at: {escape(str(summary_payload.get("created_at", "")))}</p>
  <p class="meta">Mode: {escape(str(summary_payload.get("mode", "")))} | Input: {escape(str(summary_payload.get("input_name", "")))}</p>

  <section class="grid">
    <div class="panel">
      <h2>Run Summary</h2>
      <ul>{summary_items}</ul>
    </div>
    <div class="panel">
      <h2>Settings</h2>
      <ul>{setting_items}</ul>
    </div>
  </section>

  <section class="grid">
    <div class="panel">
      <h2>Evaluation Metrics</h2>
      {metrics_html}
    </div>
    <div class="panel">
      <h2>Prediction Distribution</h2>
      {count_bars}
    </div>
  </section>

  <section class="panel">
    <h2>Confusion Matrix</h2>
    {matrix_html or "<p>Actual label was not selected.</p>"}
  </section>

  <section class="panel">
    <h2>Saved Graphs</h2>
    <div class="chart-grid">{charts_html}</div>
  </section>

  <section class="panel">
    <h2>Probability Timeline</h2>
    <div class="timeline">{timeline_html}</div>
  </section>
</body>
</html>
"""


def save_prediction_run(
    mode: str,
    input_name: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    settings: dict[str, Any],
    actual_label: str | None,
) -> dict[str, Any]:
    created_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{created_at}_{clean_name(mode)}_{clean_name(Path(input_name).stem)}"
    run_dir = PREDICTION_RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    evaluation = evaluate_sequence_predictions(rows, actual_label)
    log_path = run_dir / "sequence_log.csv"
    summary_path = run_dir / "summary.json"
    report_path = run_dir / "report.html"
    metrics_path = run_dir / "metrics.csv"
    matrix_path = run_dir / "confusion_matrix.csv"

    row_df = pd.DataFrame(rows)
    if actual_label is not None and not row_df.empty:
        row_df["actual_label"] = actual_label
    row_df.to_csv(log_path, index=False)

    files = {
        "sequence_log_csv": str(log_path),
        "summary_json": str(summary_path),
        "report_html": str(report_path),
    }
    if evaluation is not None:
        metrics_dataframe(evaluation).to_csv(metrics_path, index=False)
        confusion_matrix_dataframe(evaluation).to_csv(matrix_path)
        files["metrics_csv"] = str(metrics_path)
        files["confusion_matrix_csv"] = str(matrix_path)

    files.update(save_run_charts(run_dir, rows, summary, evaluation))

    summary_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "input_name": input_name,
        "settings": settings,
        "actual_label": actual_label,
        "summary": summary,
        "evaluation": evaluation,
        "files": files,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    report_path.write_text(build_html_report(rows, summary_payload), encoding="utf-8")

    return summarize_run_dir(run_dir)


def run_file_links(run_id: str, summary: dict[str, Any]) -> dict[str, str]:
    files = summary.get("files", {})
    if not isinstance(files, dict):
        return {}
    return {
        key: f"/api/runs/{run_id}/files/{key}"
        for key in files
    }


def get_run_dir(run_id: str) -> Path:
    base = PREDICTION_RUNS_DIR.resolve()
    run_dir = (PREDICTION_RUNS_DIR / run_id).resolve()
    if run_dir != base and base not in run_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid run id.")
    if not run_dir.exists() or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_dir


def load_run_summary(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return {}
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def summarize_run_dir(run_dir: Path) -> dict[str, Any]:
    summary = load_run_summary(run_dir)
    run_id = run_dir.name
    payload = {
        "id": run_id,
        "created_at": summary.get("created_at"),
        "mode": summary.get("mode"),
        "input_name": summary.get("input_name"),
        "actual_label": summary.get("actual_label"),
        "summary": summary.get("summary", {}),
        "evaluation": summary.get("evaluation"),
        "settings": summary.get("settings", {}),
        "files": run_file_links(run_id, summary),
    }
    return payload


class WebcamRequest(BaseModel):
    sequence_length: int = 30
    sequence_stride: int = 15
    frame_stride: int = 3
    suspicious_threshold: float = 0.5
    use_yolo: bool = True
    camera_index: int = 0
    duration_seconds: int = 30
    actual_label: str | None = "unknown"


webcam_lock = threading.Lock()
webcam_stop_event = threading.Event()
webcam_thread: threading.Thread | None = None
latest_jpeg: bytes | None = None
jpeg_lock = threading.Lock()
WEBCAM_WARMUP_SECONDS = 1.0
LIVE_CAMERA_WIDTH = 640
LIVE_CAMERA_HEIGHT = 480
LIVE_ANALYSIS_WIDTH = 640
LIVE_DISPLAY_FPS = 12.0
LIVE_YOLO_INTERVAL = 1
cached_prediction_model: Any | None = None
prediction_model_lock = threading.Lock()
webcam_state: dict[str, Any] = {
    "running": False,
    "phase": "stopped",
    "status": "stopped",
    "reason": "not started",
    "probability": 0.0,
    "camera_index": 0,
    "duration_seconds": 0,
    "elapsed_seconds": 0.0,
    "warmup_seconds": 0.0,
    "captured_frames": 0,
    "processed_sampled_frames": 0,
    "sequences_checked": 0,
    "suspicious_sequences": 0,
    "normal_sequences": 0,
    "object_detections": 0,
    "phone_detections": 0,
    "book_copy_detections": 0,
    "chit_detections": 0,
    "laptop_detections": 0,
    "object_score": 0.0,
    "object_rule_triggered": False,
    "object_reason": "normal",
    "sequence_log": [],
    "run": None,
    "error": None,
    "updated_at": None,
}


def get_prediction_model() -> Any:
    global cached_prediction_model
    with prediction_model_lock:
        if cached_prediction_model is None:
            from tensorflow.keras.models import load_model

            cached_prediction_model = load_model(MODEL_PATH, compile=False)
        return cached_prediction_model


def set_webcam_state(**updates: Any) -> None:
    with webcam_lock:
        webcam_state.update(updates)
        webcam_state["updated_at"] = datetime.now().isoformat(timespec="seconds")


def read_webcam_state() -> dict[str, Any]:
    with webcam_lock:
        return json.loads(json.dumps(webcam_state, default=str))


def set_latest_jpeg(frame_bytes: bytes | None) -> None:
    global latest_jpeg
    with jpeg_lock:
        latest_jpeg = frame_bytes


def get_latest_jpeg() -> bytes | None:
    with jpeg_lock:
        return latest_jpeg


def live_webcam_worker(request: WebcamRequest) -> None:
    import cv2

    actual_label = actual_label_from_value(request.actual_label)
    sequence_config = SequenceConfig(
        sequence_length=int(request.sequence_length),
        sequence_stride=int(request.sequence_stride),
        suspicious_threshold=float(request.suspicious_threshold),
    )
    frame_stride = max(1, int(request.frame_stride))
    duration_seconds = max(1, int(request.duration_seconds))
    camera_index = int(request.camera_index)
    use_yolo = bool(request.use_yolo)

    frame_window: deque[dict[str, Any]] = deque(maxlen=sequence_config.sequence_length)
    sequence_log: list[dict[str, Any]] = []
    analyzed_feature_rows: list[dict[str, Any]] = []
    live_object_summary: dict[str, Any] = summarize_object_evidence(pd.DataFrame())
    status = "starting"
    reason = "opening webcam"
    probability = 0.0
    suspicious_count = 0
    processed_frames = 0
    sequences_checked = 0
    warmup_start_time = time.time()
    active_start_time: float | None = None
    warmup_seconds = 0.0
    captured_frames = 0
    active_elapsed = 0.0
    extractor: CheatingFeatureExtractor | None = None
    cap = None
    capture_thread: threading.Thread | None = None
    capture_stop_event = threading.Event()
    capture_lock = threading.Lock()
    capture_data: dict[str, Any] = {
        "frame": None,
        "frame_no": 0,
        "timestamp_sec": 0.0,
        "captured_frames": 0,
        "error": None,
    }
    display_data: dict[str, Any] = {
        "phase": "starting",
        "status": status,
        "reason": reason,
        "probability": probability,
        "processed_frames": 0,
    }

    def resize_to_width(frame: np.ndarray, max_width: int) -> np.ndarray:
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame
        new_height = max(1, int(height * (max_width / width)))
        return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)

    def open_capture():
        backends = [cv2.CAP_ANY]
        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            backends.insert(0, cv2.CAP_DSHOW)

        for backend in backends:
            candidate = (
                cv2.VideoCapture(camera_index, backend)
                if backend != cv2.CAP_ANY
                else cv2.VideoCapture(camera_index)
            )
            if candidate.isOpened():
                candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, LIVE_CAMERA_WIDTH)
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, LIVE_CAMERA_HEIGHT)
                candidate.set(cv2.CAP_PROP_FPS, 30)
                return candidate
            candidate.release()
        return None

    def encode_display_frame(frame: np.ndarray, info: dict[str, Any]) -> bytes | None:
        display_frame = resize_to_width(frame, 960).copy()
        display_status = str(info.get("status", "warming_up"))
        display_phase = str(info.get("phase", "warming_up"))
        display_reason = str(info.get("reason", "collecting frames"))
        display_probability = float(info.get("probability", 0.0) or 0.0)

        color = (0, 0, 255) if display_status == "suspicious" else (0, 180, 0)
        if display_phase in {"starting", "warming_up"} or display_status in {"starting", "warming_up", "collecting_sequence"}:
            color = (255, 180, 0)

        label = display_status.replace("_", " ").upper()
        cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 88), (0, 0, 0), -1)
        cv2.putText(
            display_frame,
            f"Status: {label}",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display_frame,
            f"Score: {display_probability:.2f} | Reason: {display_reason}",
            (18, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        ok, buffer = cv2.imencode(".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        return buffer.tobytes() if ok else None

    def capture_loop() -> None:
        frame_no = 0
        last_display_at = 0.0
        min_display_interval = 1.0 / LIVE_DISPLAY_FPS
        while not capture_stop_event.is_set() and not webcam_stop_event.is_set():
            ok, frame = cap.read() if cap is not None else (False, None)
            if not ok or frame is None:
                with capture_lock:
                    capture_data["error"] = "webcam frame could not be read"
                break

            frame_no += 1
            now = time.time()
            timestamp_sec = now - warmup_start_time
            with capture_lock:
                capture_data["frame"] = frame
                capture_data["frame_no"] = frame_no
                capture_data["timestamp_sec"] = timestamp_sec
                capture_data["captured_frames"] = frame_no
                info = display_data.copy()

            if now - last_display_at >= min_display_interval:
                if timestamp_sec >= WEBCAM_WARMUP_SECONDS and info.get("phase") == "warming_up":
                    info["phase"] = "running"
                    info["status"] = "collecting_sequence"
                    info["reason"] = (
                        f"collecting sequence {info.get('processed_frames', 0)} / "
                        f"{sequence_config.sequence_length}"
                    )

                frame_bytes = encode_display_frame(frame, info)
                if frame_bytes is not None:
                    set_latest_jpeg(frame_bytes)
                last_display_at = now

            time.sleep(0.001)

    def publish_state(phase: str) -> None:
        with capture_lock:
            display_data.update(
                {
                    "phase": phase,
                    "status": status,
                    "reason": reason,
                    "probability": probability,
                    "processed_frames": processed_frames,
                }
            )
        set_webcam_state(
            running=True,
            phase=phase,
            status=status,
            reason=reason,
            probability=round(probability, 4),
            elapsed_seconds=round(active_elapsed, 2),
            warmup_seconds=round(warmup_seconds, 2),
            captured_frames=captured_frames,
            processed_sampled_frames=processed_frames,
            sequences_checked=sequences_checked,
            suspicious_sequences=suspicious_count,
            normal_sequences=max(0, sequences_checked - suspicious_count),
            object_detections=int(live_object_summary.get("object_detections", 0) or 0),
            phone_detections=int(live_object_summary.get("phone_detections", 0) or 0),
            book_copy_detections=int(live_object_summary.get("book_copy_detections", 0) or 0),
            chit_detections=int(live_object_summary.get("chit_detections", 0) or 0),
            laptop_detections=int(live_object_summary.get("laptop_detections", 0) or 0),
            object_score=float(live_object_summary.get("object_score", 0.0) or 0.0),
            object_rule_triggered=bool(live_object_summary.get("object_rule_triggered", False)),
            object_reason=str(live_object_summary.get("object_reason", "normal")),
            sequence_log=sequence_log[-100:],
        )

    set_webcam_state(
        running=True,
        phase="starting",
        status=status,
        reason=reason,
        probability=probability,
        camera_index=camera_index,
        duration_seconds=duration_seconds,
        elapsed_seconds=0.0,
        warmup_seconds=0.0,
        captured_frames=0,
        processed_sampled_frames=0,
        sequences_checked=0,
        suspicious_sequences=0,
        normal_sequences=0,
        object_detections=0,
        phone_detections=0,
        book_copy_detections=0,
        chit_detections=0,
        laptop_detections=0,
        object_score=0.0,
        object_rule_triggered=False,
        object_reason="normal",
        sequence_log=[],
        run=None,
        error=None,
    )
    set_latest_jpeg(None)

    try:
        cap = open_capture()
        if cap is None:
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        capture_thread = threading.Thread(target=capture_loop, daemon=True)
        capture_thread.start()

        status = "starting"
        reason = "loading model and detectors"
        publish_state("starting")
        model = get_prediction_model()
        feature_columns = load_model_feature_columns(MODEL_PATH)
        model(np.zeros((1, sequence_config.sequence_length, len(feature_columns)), dtype="float32"), training=False)
        extractor = CheatingFeatureExtractor(use_yolo=use_yolo)

        warmup_start_time = time.time()
        status = "warming_up"
        reason = "camera settling"
        publish_state("warming_up")

        last_processed_frame_no = 0
        while not webcam_stop_event.is_set():
            now = time.time()
            with capture_lock:
                capture_error = capture_data.get("error")
                captured_frame = capture_data.get("frame")
                captured_frame_no = int(capture_data.get("frame_no", 0))
                captured_timestamp = float(capture_data.get("timestamp_sec", 0.0))
                captured_frames = int(capture_data.get("captured_frames", 0))

            if capture_error:
                reason = str(capture_error)
                status = "stopped"
                break

            if active_start_time is None:
                warmup_seconds = max(0.0, now - warmup_start_time)
                if warmup_seconds >= WEBCAM_WARMUP_SECONDS:
                    active_start_time = now
                    active_elapsed = 0.0
                    frame_window.clear()
                    processed_frames = 0
                    last_processed_frame_no = 0
                    status = "collecting_sequence"
                    reason = f"collecting sequence 0 / {sequence_config.sequence_length}"
                    publish_state("running")
                else:
                    status = "warming_up"
                    reason = "camera settling"
                    active_elapsed = 0.0
                    publish_state("warming_up")
                    time.sleep(0.01)
                    continue

            active_elapsed = max(0.0, time.time() - active_start_time)
            if active_elapsed >= duration_seconds:
                break

            if captured_frame is None or captured_frame_no <= last_processed_frame_no:
                publish_state("running")
                time.sleep(0.01)
                continue

            if captured_frame_no - last_processed_frame_no >= frame_stride:
                frame_for_analysis = resize_to_width(captured_frame, LIVE_ANALYSIS_WIDTH).copy()
                last_processed_frame_no = captured_frame_no
                processed_frames += 1
                detect_objects = use_yolo and (
                    processed_frames == 1 or processed_frames % LIVE_YOLO_INTERVAL == 0
                )
                features = extractor.extract_frame(
                    frame=frame_for_analysis,
                    video_name=f"webcam_{camera_index}",
                    video_path=f"webcam:{camera_index}",
                    frame_no=captured_frame_no,
                    timestamp_sec=captured_timestamp,
                    label=0,
                    detect_objects=detect_objects,
                )
                feature_row = features.to_row()
                frame_window.append(feature_row)
                analyzed_feature_rows.append(feature_row)
                live_object_summary = summarize_object_evidence(pd.DataFrame(analyzed_feature_rows))
                if status == "collecting_sequence":
                    reason = f"collecting sequence {len(frame_window)} / {sequence_config.sequence_length}"

                ready_for_prediction = (
                    len(frame_window) == sequence_config.sequence_length
                    and (
                        processed_frames == sequence_config.sequence_length
                        or (processed_frames - sequence_config.sequence_length)
                        % sequence_config.sequence_stride
                        == 0
                    )
                )

                if ready_for_prediction:
                    sequences_checked += 1
                    window_df = pd.DataFrame(list(frame_window))
                    x = window_df[feature_columns].astype("float32").to_numpy()
                    x = np.expand_dims(x, axis=0)

                    model_probability = float(np.asarray(model(x, training=False)).reshape(-1)[0])
                    raw_model_suspicious = model_probability >= sequence_config.suspicious_threshold
                    rule_triggered, rule_reason = infer_sequence_rule(window_df)
                    object_evidence = summarize_object_evidence(window_df)
                    object_score = float(object_evidence["object_score"])
                    rule_score = rule_evidence_score(window_df, rule_triggered)
                    model_supported, model_support_reason = infer_model_support(window_df)
                    model_suspicious = bool(raw_model_suspicious and model_supported)
                    is_suspicious = bool(model_suspicious or rule_triggered)
                    probability = max(
                        object_score,
                        rule_score if rule_triggered else 0.0,
                        model_probability if model_suspicious else 0.0,
                    )

                    status = "suspicious" if is_suspicious else "normal"
                    reason = rule_reason if rule_triggered else model_support_reason if model_suspicious else "normal"

                    if is_suspicious:
                        suspicious_count += 1

                    start_time = max(0.0, float(window_df["timestamp_sec"].iloc[0]) - warmup_seconds)
                    end_time = max(0.0, float(window_df["timestamp_sec"].iloc[-1]) - warmup_seconds)
                    sequence_log.append(
                        {
                            "sequence": sequences_checked,
                            "start_time": round(start_time, 2),
                            "end_time": round(end_time, 2),
                            "time_sec": round(active_elapsed, 2),
                            "status": status,
                            "prediction": status,
                            "probability": round(probability, 4),
                            "suspicious_probability": round(probability, 4),
                            "model_probability": round(model_probability, 4),
                            "model_prediction": "suspicious" if raw_model_suspicious else "normal",
                            "model_supported": bool(model_supported),
                            "rule_triggered": bool(rule_triggered),
                            "reason": reason,
                            **object_evidence,
                        }
                    )

            publish_state("running")
            time.sleep(0.002)
    except Exception as exc:
        set_webcam_state(
            running=False,
            phase="error",
            status="error",
            reason=str(exc),
            error=str(exc),
        )
        return
    finally:
        capture_stop_event.set()
        if capture_thread is not None and capture_thread.is_alive():
            capture_thread.join(timeout=2)
        if cap is not None:
            cap.release()
        if extractor is not None:
            extractor.close()

    object_summary = summarize_object_evidence(pd.DataFrame(analyzed_feature_rows))
    decision = summarize_run_decision(sequence_log, object_summary)
    final_status = str(decision["overall_status"])
    percentages = behavior_percentages(sequence_log)
    max_suspicious_probability = max(
        [float(row.get("suspicious_probability", 0.0) or 0.0) for row in sequence_log],
        default=0.0,
    )
    max_suspicious_probability = max(
        max_suspicious_probability,
        float(object_summary["object_score"]),
    )
    settings = {
        "sequence_length": sequence_config.sequence_length,
        "sequence_stride": sequence_config.sequence_stride,
        "frame_stride": frame_stride,
        "suspicious_threshold": sequence_config.suspicious_threshold,
        "use_yolo": use_yolo,
        "camera_index": camera_index,
        "duration_seconds": duration_seconds,
        "live_yolo_interval": LIVE_YOLO_INTERVAL if use_yolo else 0,
        "live_analysis_width": LIVE_ANALYSIS_WIDTH,
    }
    summary = {
        "overall_status": final_status,
        "last_probability": round(probability, 4),
        "max_suspicious_probability": round(max_suspicious_probability, 4),
        "decision_rule": decision["decision_rule"],
        "decision_reason": decision["decision_reason"],
        "warmup_seconds": round(warmup_seconds, 2),
        "requested_test_seconds": duration_seconds,
        "captured_frames": int(capture_data.get("captured_frames", 0)),
        "processed_sampled_frames": processed_frames,
        "sequences_checked": sequences_checked,
        "suspicious_sequences": suspicious_count,
        "severe_suspicious_sequences": decision["severe_suspicious_sequences"],
        "behavioral_suspicious_sequences": decision["behavioral_suspicious_sequences"],
        "behavioral_suspicious_ratio": decision["behavioral_suspicious_ratio"],
        **percentages,
        **object_summary,
        "normal_sequences": max(0, sequences_checked - suspicious_count),
    }
    run = save_prediction_run(
        mode="live_webcam",
        input_name=f"webcam_{camera_index}",
        rows=sequence_log,
        summary=summary,
        settings=settings,
        actual_label=actual_label,
    )
    set_webcam_state(
        running=False,
        phase="completed",
        status=final_status,
        reason=decision["decision_reason"],
        probability=round(probability, 4),
        elapsed_seconds=round(active_elapsed, 2),
        warmup_seconds=round(warmup_seconds, 2),
        captured_frames=int(capture_data.get("captured_frames", 0)),
        processed_sampled_frames=processed_frames,
        sequences_checked=sequences_checked,
        suspicious_sequences=suspicious_count,
        normal_sequences=max(0, sequences_checked - suspicious_count),
        **object_summary,
        run=run,
        sequence_log=sequence_log[-100:],
    )


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "ok": True,
        "model_exists": MODEL_PATH.exists(),
        "metadata_exists": METADATA_PATH.exists(),
        "frontend_built": (FRONTEND_DIST / "index.html").exists(),
    }


@app.get("/api/model")
def api_model() -> dict[str, Any]:
    metadata = load_model_metadata()
    return {
        "model_exists": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "metadata_path": str(METADATA_PATH),
        "metadata": metadata,
        "feature_columns": load_model_feature_columns(MODEL_PATH),
        "available_feature_columns": FEATURE_COLUMNS,
        "default_settings": default_settings(),
    }


@app.post("/api/analyze-video")
async def api_analyze_video(
    video: UploadFile = File(...),
    sequence_length: int = Form(...),
    sequence_stride: int = Form(...),
    frame_stride: int = Form(...),
    suspicious_threshold: float = Form(...),
    use_yolo: bool = Form(True),
    actual_label: str = Form("unknown"),
) -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=409, detail=f"Train the model first. Expected models/{DEFAULT_MODEL_NAME}.")
    label = actual_label_from_value(actual_label)
    suffix = Path(video.filename or "uploaded.mp4").suffix or ".mp4"

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_path = Path(tmp_dir) / f"upload{suffix}"
        content = await video.read()
        temp_path.write_bytes(content)

        config = SequenceConfig(
            sequence_length=int(sequence_length),
            sequence_stride=int(sequence_stride),
            suspicious_threshold=float(suspicious_threshold),
        )
        result = predict_video(
            video_path=temp_path,
            model_path=MODEL_PATH,
            sequence_config=config,
            use_yolo=bool(use_yolo),
            frame_stride=int(frame_stride),
        )

    sequence_rows = result["sequence_predictions"]
    settings = {
        "sequence_length": int(sequence_length),
        "sequence_stride": int(sequence_stride),
        "frame_stride": int(frame_stride),
        "suspicious_threshold": float(suspicious_threshold),
        "use_yolo": bool(use_yolo),
    }
    summary = {
        "overall_status": result["overall_status"],
        "max_suspicious_probability": result["max_suspicious_probability"],
        "decision_rule": result["decision_rule"],
        "decision_reason": result["decision_reason"],
        "suspicious_sequences": result["suspicious_sequences"],
        "severe_suspicious_sequences": result["severe_suspicious_sequences"],
        "behavioral_suspicious_sequences": result["behavioral_suspicious_sequences"],
        "behavioral_suspicious_ratio": result["behavioral_suspicious_ratio"],
        "normal_behavior_percentage": result["normal_behavior_percentage"],
        "suspicious_behavior_percentage": result["suspicious_behavior_percentage"],
        "object_detections": result["object_detections"],
        "phone_detections": result["phone_detections"],
        "book_copy_detections": result["book_copy_detections"],
        "chit_detections": result["chit_detections"],
        "laptop_detections": result["laptop_detections"],
        "object_score": result["object_score"],
        "object_rule_min_detections": result["object_rule_min_detections"],
        "phone_rule_min_detections": result["phone_rule_min_detections"],
        "object_rule_triggered": result["object_rule_triggered"],
        "object_reason": result["object_reason"],
        "model_suspicious_sequences": result["model_suspicious_sequences"],
        "total_sequences": result["total_sequences"],
        "top_reasons": result["top_reasons"],
    }
    run = save_prediction_run(
        mode="upload_video",
        input_name=video.filename or "uploaded_video",
        rows=sequence_rows,
        summary=summary,
        settings=settings,
        actual_label=label,
    )
    return {
        "result": result,
        "run": run,
        "evaluation": run.get("evaluation"),
    }


@app.get("/api/runs")
def api_runs() -> list[dict[str, Any]]:
    if not PREDICTION_RUNS_DIR.exists():
        return []
    run_dirs = [path for path in PREDICTION_RUNS_DIR.iterdir() if path.is_dir()]
    return [summarize_run_dir(path) for path in sorted(run_dirs, key=lambda item: item.name, reverse=True)]


@app.get("/api/runs/{run_id}")
def api_run_summary(run_id: str) -> dict[str, Any]:
    return summarize_run_dir(get_run_dir(run_id))


@app.get("/api/runs/{run_id}/sequence-log")
def api_run_sequence_log(run_id: str) -> list[dict[str, Any]]:
    run_dir = get_run_dir(run_id)
    log_path = run_dir / "sequence_log.csv"
    if not log_path.exists():
        return []
    return pd.read_csv(log_path).fillna("").to_dict(orient="records")


@app.get("/api/runs/{run_id}/files/{file_key}")
def api_run_file(run_id: str, file_key: str):
    run_dir = get_run_dir(run_id)
    summary = load_run_summary(run_dir)
    files = summary.get("files", {})
    if not isinstance(files, dict) or file_key not in files:
        raise HTTPException(status_code=404, detail="File not found.")
    path = Path(str(files[file_key])).resolve()
    if run_dir.resolve() not in path.parents and path != run_dir.resolve():
        raise HTTPException(status_code=400, detail="Invalid file path.")
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path)


@app.post("/api/webcam/start")
def api_webcam_start(request: WebcamRequest = Body(...)) -> dict[str, Any]:
    global webcam_thread
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=409, detail=f"Train the model first. Expected models/{DEFAULT_MODEL_NAME}.")
    actual_label_from_value(request.actual_label)
    with webcam_lock:
        if webcam_state.get("running"):
            raise HTTPException(status_code=409, detail="Webcam test is already running.")
    webcam_stop_event.clear()
    webcam_thread = threading.Thread(target=live_webcam_worker, args=(request,), daemon=True)
    webcam_thread.start()
    time.sleep(0.1)
    return read_webcam_state()


@app.post("/api/webcam/stop")
def api_webcam_stop() -> dict[str, Any]:
    webcam_stop_event.set()
    return read_webcam_state()


@app.get("/api/webcam/status")
def api_webcam_status() -> dict[str, Any]:
    return read_webcam_state()


@app.get("/api/webcam/frame")
def api_webcam_frame():
    frame = get_latest_jpeg()
    if frame is None:
        return Response(status_code=204)
    return Response(content=frame, media_type="image/jpeg")


@app.get("/api/webcam/feed")
def api_webcam_feed():
    def generate():
        while True:
            frame = get_latest_jpeg()
            if frame is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.08)

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = FRONTEND_DIST / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(
        """
        <main style="font-family:Arial,sans-serif;max-width:760px;margin:48px auto;line-height:1.5">
          <h1>Exam Cheating Detection API</h1>
          <p>The API is running. Build the React UI with <code>cd frontend && npm run build</code>, or run Vite with <code>npm run dev</code>.</p>
          <p>API status: <a href="/api/health">/api/health</a></p>
        </main>
        """
    )


@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")
    target = FRONTEND_DIST / full_path
    if target.exists() and target.is_file():
        return FileResponse(target)
    index_path = FRONTEND_DIST / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return serve_index()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=5001, reload=False)
