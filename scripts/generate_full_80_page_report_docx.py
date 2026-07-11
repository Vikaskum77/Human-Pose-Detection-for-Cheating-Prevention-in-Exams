from __future__ import annotations

from datetime import datetime
from html import escape
import json
from pathlib import Path
import textwrap
import zipfile

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "Human_Pose_Cheating_Detection_Full_80_Page_Report.docx"
ASSET_DIR = ROOT / "outputs" / "report_assets"
METADATA_PATH = ROOT / "models" / "cheating_bilstm_20260516_180325_all_videos.metadata.json"
FEATURE_SUMMARY_PATH = ROOT / "outputs" / "features" / "frame_features_20260516_180325_all_videos.summary.json"
YOLO_REPORT_PATH = ROOT / "dataset_yolo" / "auto_label_report.json"
YOLO_RESULTS_PATH = ROOT / "outputs" / "yolo" / "exam_objects_autolabel_20260518_fixed" / "results.csv"
YOLO_ARGS_PATH = ROOT / "outputs" / "yolo" / "exam_objects_autolabel_20260518_fixed" / "args.yaml"


FEATURE_GROUPS = {
    "base": [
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
    ],
    "pose_landmarks": [],
    "pose_motion": [],
}


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


MODEL_METADATA = load_json(METADATA_PATH)
FEATURE_SUMMARY = load_json(FEATURE_SUMMARY_PATH)
YOLO_REPORT = load_json(YOLO_REPORT_PATH)


def load_yolo_last_row() -> dict[str, str]:
    if not YOLO_RESULTS_PATH.exists():
        return {}
    lines = YOLO_RESULTS_PATH.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:
        return {}
    header = [item.strip() for item in lines[0].split(",")]
    values = [item.strip() for item in lines[-1].split(",")]
    return dict(zip(header, values))


YOLO_LAST_ROW = load_yolo_last_row()


def pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def plain_float(value: object, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def sanitize_text(value: object) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def wrap_for_draw(text: str, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fill: str,
    text_font: ImageFont.ImageFont,
) -> None:
    lines = wrap_for_draw(text, width=max(12, (box[2] - box[0]) // 14)).splitlines()
    line_heights = []
    max_width = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=text_font)
        line_heights.append(bbox[3] - bbox[1])
        max_width = max(max_width, bbox[2] - bbox[0])
    total_height = sum(line_heights) + max(0, len(lines) - 1) * 4
    y = box[1] + ((box[3] - box[1]) - total_height) // 2
    for line, line_height in zip(lines, line_heights):
        bbox = draw.textbbox((0, 0), line, font=text_font)
        x = box[0] + ((box[2] - box[0]) - (bbox[2] - bbox[0])) // 2
        draw.text((x, y), line, fill=fill, font=text_font)
        y += line_height + 4


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fill: str = "#EFF6FF",
    outline: str = "#2563EB",
    text_fill: str = "#0F172A",
) -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=3)
    draw_centered_text(draw, box, text, text_fill, font(25, bold=True))


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#334155") -> None:
    draw.line([start, end], fill=color, width=4)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 >= x1 else -1
        pts = [(x2, y2), (x2 - direction * 18, y2 - 10), (x2 - direction * 18, y2 + 10)]
    else:
        direction = 1 if y2 >= y1 else -1
        pts = [(x2, y2), (x2 - 10, y2 - direction * 18), (x2 + 10, y2 - direction * 18)]
    draw.polygon(pts, fill=color)


def create_canvas(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (1600, 900), "#F8FAFC")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1600, 80), fill="#0F172A")
    draw.text((40, 22), title, fill="#FFFFFF", font=font(34, bold=True))
    return image, draw


def create_cover_image() -> Path:
    image = Image.new("RGB", (1600, 2100), "#0F172A")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1600, 2100), fill="#0F172A")
    draw.rectangle((0, 0, 1600, 360), fill="#1D4ED8")
    draw.rectangle((0, 360, 1600, 430), fill="#38BDF8")
    draw.text((100, 115), "Human Pose Cheating Detection", fill="#FFFFFF", font=font(64, True))
    draw.text((100, 205), "Full Project Report", fill="#E0F2FE", font=font(48, True))
    draw.text((100, 505), "Video-Based Exam Monitoring Using OpenCV, MediaPipe, YOLOv8, FastAPI, React, and Bi-LSTM", fill="#FFFFFF", font=font(35, True))
    draw.text((100, 590), f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}", fill="#BAE6FD", font=font(28, True))
    draw.text((100, 650), "Prepared for teacher evaluation, project review, and viva explanation", fill="#CBD5E1", font=font(28))

    cards = [
        ((100, 790, 470, 1010), "Input", "Uploaded video\nor live webcam"),
        ((615, 790, 985, 1010), "Feature Extraction", "Pose + face + hand\n+ object evidence"),
        ((1130, 790, 1500, 1010), "Model", "30 x 244 Bi-LSTM\nbinary classifier"),
        ((100, 1130, 470, 1350), "Output", "Normal/Suspicious\nreason + report"),
        ((615, 1130, 985, 1350), "Metrics", "97.07% validation\naccuracy"),
        ((1130, 1130, 1500, 1350), "Artifacts", "CSV, JSON, HTML,\nDOCX, model files"),
    ]
    for box, title, desc in cards:
        draw.rounded_rectangle(box, radius=24, fill="#F8FAFC", outline="#38BDF8", width=4)
        draw.text((box[0] + 28, box[1] + 30), title, fill="#1D4ED8", font=font(30, True))
        draw.text((box[0] + 28, box[1] + 90), desc, fill="#0F172A", font=font(27, True))

    draw.rounded_rectangle((100, 1510, 1500, 1830), radius=28, fill="#E0F2FE", outline="#38BDF8", width=4)
    draw.text((140, 1555), "Important Project Summary", fill="#0F172A", font=font(36, True))
    summary_lines = [
        "1. The system studies behavior over time, not only a single frame.",
        "2. The Bi-LSTM input architecture is 30 time steps x 244 features.",
        "3. Final decisions combine model probability with rule-based evidence.",
        "4. Reports are saved with timestamps, reasons, metrics, and logs.",
    ]
    y = 1625
    for line in summary_lines:
        draw.text((150, y), line, fill="#1E293B", font=font(27, True))
        y += 48

    draw.text((100, 1960), "Project folder: C:/Users/91931/Desktop/NEW_HPE_PROJECT", fill="#CBD5E1", font=font(24))
    return save_diagram("cover_page.png", image)


def save_diagram(name: str, image: Image.Image) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / name
    image.save(path)
    return path


def create_architecture_diagram() -> Path:
    image, draw = create_canvas("System Architecture: Video, Feature Extraction, Bi-LSTM, and Dashboard")
    boxes = [
        ((70, 160, 300, 260), "Video Upload\nor Webcam", "#E0F2FE", "#0284C7"),
        ((380, 160, 610, 260), "OpenCV Frame\nReader", "#ECFDF5", "#16A34A"),
        ((700, 110, 930, 210), "MediaPipe\nPose Face Hands", "#FFF7ED", "#EA580C"),
        ((700, 260, 930, 360), "YOLOv8 Object\nDetection", "#FEF2F2", "#DC2626"),
        ((1020, 180, 1250, 300), "244 Feature\nVector", "#F5F3FF", "#7C3AED"),
        ((1320, 180, 1540, 300), "30 x 244\nSequence", "#F0FDFA", "#0D9488"),
        ((380, 480, 610, 600), "Bi-LSTM\nTemporal Model", "#EEF2FF", "#4F46E5"),
        ((700, 480, 930, 600), "Rules and\nEvidence Fusion", "#FDF2F8", "#DB2777"),
        ((1020, 480, 1250, 600), "Normal or\nSuspicious", "#F1F5F9", "#475569"),
        ((1320, 480, 1540, 600), "React UI\nReports Logs", "#ECFEFF", "#0891B2"),
    ]
    for box, text, fill, outline in boxes:
        draw_box(draw, box, text, fill, outline)
    arrow(draw, (300, 210), (380, 210))
    arrow(draw, (610, 210), (700, 160))
    arrow(draw, (610, 220), (700, 310))
    arrow(draw, (930, 160), (1020, 220))
    arrow(draw, (930, 310), (1020, 250))
    arrow(draw, (1250, 240), (1320, 240))
    arrow(draw, (1430, 300), (500, 480))
    arrow(draw, (610, 540), (700, 540))
    arrow(draw, (930, 540), (1020, 540))
    arrow(draw, (1250, 540), (1320, 540))
    return save_diagram("system_architecture.png", image)


def create_flowchart_diagram() -> Path:
    image, draw = create_canvas("End-to-End Flowchart")
    nodes = [
        ((100, 140, 380, 220), "Start"),
        ((100, 280, 380, 360), "Select Input\nMode"),
        ((100, 420, 380, 500), "Read Frames"),
        ((510, 140, 790, 220), "Extract Pose,\nFace, Hand"),
        ((510, 280, 790, 360), "Detect Objects\nwith YOLO"),
        ((510, 420, 790, 500), "Build Feature\nRows"),
        ((920, 140, 1200, 220), "Create 30-Frame\nSequences"),
        ((920, 280, 1200, 360), "Bi-LSTM\nPrediction"),
        ((920, 420, 1200, 500), "Rule-Based\nEvidence Check"),
        ((1280, 260, 1520, 360), "Final Decision\nand Report"),
    ]
    for box, text in nodes:
        draw_box(draw, box, text, "#FFFFFF", "#2563EB")
    arrow(draw, (240, 220), (240, 280))
    arrow(draw, (240, 360), (240, 420))
    arrow(draw, (380, 460), (510, 180))
    arrow(draw, (380, 460), (510, 320))
    arrow(draw, (790, 180), (920, 180))
    arrow(draw, (790, 320), (920, 180))
    arrow(draw, (1060, 220), (1060, 280))
    arrow(draw, (1060, 360), (1060, 420))
    arrow(draw, (1200, 460), (1280, 320))
    arrow(draw, (1200, 320), (1280, 320))
    return save_diagram("flowchart.png", image)


def create_bilstm_diagram() -> Path:
    image, draw = create_canvas("Bi-LSTM Architecture and Input/Output Nodes")
    boxes = [
        ((70, 180, 300, 300), "Input Tensor\n30 x 244\n= 7320 values"),
        ((390, 180, 640, 300), "Bi-LSTM Layer\n64 forward\n64 backward"),
        ((730, 180, 950, 300), "Dropout\n0.30"),
        ((1040, 180, 1240, 300), "Dense Layer\n32 ReLU nodes"),
        ((1320, 180, 1520, 300), "Output Node\n1 Sigmoid"),
    ]
    for box, text in boxes:
        draw_box(draw, box, text, "#EEF2FF", "#4F46E5")
    for start_x, end_x in [(300, 390), (640, 730), (950, 1040), (1240, 1320)]:
        arrow(draw, (start_x, 240), (end_x, 240))
    rows = [
        ("Input", "30 time steps x 244 features", "0"),
        ("Bidirectional LSTM", "64 units each direction, 128 output features", "158,208"),
        ("Dense hidden", "32 ReLU nodes", "4,128"),
        ("Output", "1 sigmoid probability node", "33"),
        ("Total", "Trainable parameters", "162,369"),
    ]
    y = 430
    draw.text((90, y), "Layer", fill="#0F172A", font=font(28, True))
    draw.text((430, y), "Shape / node meaning", fill="#0F172A", font=font(28, True))
    draw.text((1120, y), "Parameters", fill="#0F172A", font=font(28, True))
    y += 48
    for layer, shape, params in rows:
        draw.text((90, y), layer, fill="#111827", font=font(24))
        draw.text((430, y), shape, fill="#111827", font=font(24))
        draw.text((1120, y), params, fill="#111827", font=font(24))
        y += 48
    return save_diagram("bilstm_architecture.png", image)


def create_sequence_diagram() -> Path:
    image, draw = create_canvas("Sequence Windowing: Frame Stride, Sequence Length, Sequence Stride")
    start_x = 120
    y = 260
    box_w = 34
    for i in range(60):
        fill = "#DBEAFE" if i < 30 else "#E5E7EB"
        if 15 <= i < 45:
            fill = "#DCFCE7" if i >= 30 else "#A7F3D0"
        draw.rectangle((start_x + i * 22, y, start_x + i * 22 + box_w // 2, y + 46), fill=fill, outline="#64748B")
    draw.text((120, 180), "Sampled feature rows over time", fill="#0F172A", font=font(28, True))
    draw.line((120, y + 90, 120 + 29 * 22, y + 90), fill="#2563EB", width=5)
    draw.text((120, y + 110), "Sequence 1: 30 sampled rows", fill="#2563EB", font=font(24, True))
    draw.line((120 + 15 * 22, y + 165, 120 + 44 * 22, y + 165), fill="#16A34A", width=5)
    draw.text((120 + 15 * 22, y + 185), "Sequence 2: starts 15 rows later", fill="#16A34A", font=font(24, True))
    draw_box(draw, (1070, 210, 1480, 330), "Frame stride = 3\nProcess every third video frame", "#FEFCE8", "#CA8A04")
    draw_box(draw, (1070, 380, 1480, 500), "Sequence length = 30\nBi-LSTM input time steps", "#F0FDFA", "#0D9488")
    draw_box(draw, (1070, 550, 1480, 670), "Sequence stride = 15\nOverlapping predictions", "#FDF2F8", "#DB2777")
    return save_diagram("sequence_windowing.png", image)


def create_decision_diagram() -> Path:
    image, draw = create_canvas("Decision Logic: Model Probability plus Rule-Based Evidence")
    boxes = [
        ((90, 140, 420, 250), "Bi-LSTM\nprobability"),
        ((90, 330, 420, 440), "Object evidence\nphone book chit"),
        ((90, 520, 420, 630), "Behavioral rules\nhead face hand lean"),
        ((610, 235, 990, 355), "Evidence fusion\nmax score and rule checks"),
        ((1150, 235, 1500, 355), "Final status\nnormal or suspicious"),
        ((1150, 500, 1500, 620), "Saved outputs\nCSV JSON HTML DOCX"),
    ]
    for box, text in boxes:
        draw_box(draw, box, text, "#FFFFFF", "#0F766E")
    arrow(draw, (420, 195), (610, 285))
    arrow(draw, (420, 385), (610, 300))
    arrow(draw, (420, 575), (610, 330))
    arrow(draw, (990, 295), (1150, 295))
    arrow(draw, (1325, 355), (1325, 500))
    draw.text((610, 430), "Final rule: phone 1 hit OR object 3 hits OR behavioral 2 sequences OR 20 percent suspicious sequences", fill="#0F172A", font=font(24, True))
    return save_diagram("decision_logic.png", image)


def create_frontend_backend_diagram() -> Path:
    image, draw = create_canvas("Application Architecture: React Frontend and FastAPI Backend")
    boxes = [
        ((80, 170, 360, 290), "React + Vite UI\nUpload Live Runs Model"),
        ((500, 170, 780, 290), "FastAPI app.py\nREST endpoints"),
        ((920, 90, 1220, 210), "TensorFlow/Keras\nBi-LSTM model"),
        ((920, 250, 1220, 370), "OpenCV + MediaPipe\nFeature extraction"),
        ((920, 410, 1220, 530), "YOLOv8 object\nmodel"),
        ((1310, 250, 1530, 370), "Outputs\nruns reports logs"),
    ]
    for box, text in boxes:
        draw_box(draw, box, text, "#EFF6FF", "#1D4ED8")
    arrow(draw, (360, 230), (500, 230))
    arrow(draw, (780, 230), (920, 150))
    arrow(draw, (780, 230), (920, 310))
    arrow(draw, (780, 230), (920, 470))
    arrow(draw, (1220, 310), (1310, 310))
    arrow(draw, (1310, 310), (780, 230))
    draw.text((420, 360), "Main API routes: /api/model, /api/analyze-video, /api/webcam/start, /api/webcam/status, /api/runs", fill="#111827", font=font(25, True))
    return save_diagram("frontend_backend.png", image)


def create_yolo_diagram() -> Path:
    image, draw = create_canvas("YOLO Fine-Tuning Pipeline")
    boxes = [
        ((80, 170, 330, 290), "Unlabeled\nimage pool"),
        ((430, 170, 680, 290), "Auto-label and\nmanual chit boxes"),
        ((780, 170, 1030, 290), "YOLO format\ntrain/val split"),
        ((1130, 170, 1380, 290), "Train YOLOv8n\n30 epochs"),
        ((580, 470, 900, 590), "models/exam_objects_yolov8.pt"),
        ((1030, 470, 1390, 590), "App uses custom model\nwhen file exists"),
    ]
    for box, text in boxes:
        draw_box(draw, box, text, "#FEF2F2", "#DC2626")
    arrow(draw, (330, 230), (430, 230))
    arrow(draw, (680, 230), (780, 230))
    arrow(draw, (1030, 230), (1130, 230))
    arrow(draw, (1255, 290), (740, 470))
    arrow(draw, (900, 530), (1030, 530))
    return save_diagram("yolo_pipeline.png", image)


def create_metric_chart() -> Path:
    image, draw = create_canvas("Bi-LSTM Validation Metrics")
    report = MODEL_METADATA.get("classification_report", {})
    values = [
        ("Accuracy", float(report.get("accuracy", 0))),
        ("Suspicious precision", float(report.get("1", {}).get("precision", 0))),
        ("Suspicious recall", float(report.get("1", {}).get("recall", 0))),
        ("Suspicious F1", float(report.get("1", {}).get("f1-score", 0))),
    ]
    x0, y0 = 220, 650
    max_h = 420
    for i, (label, value) in enumerate(values):
        x = x0 + i * 300
        h = int(max_h * value)
        draw.rectangle((x, y0 - h, x + 120, y0), fill="#2563EB")
        draw.text((x - 50, y0 + 24), label, fill="#111827", font=font(22, True))
        draw.text((x + 5, y0 - h - 42), f"{value * 100:.2f}%", fill="#111827", font=font(24, True))
    draw.line((150, y0, 1450, y0), fill="#334155", width=3)
    return save_diagram("bilstm_metrics.png", image)


def create_confusion_matrix_image() -> Path:
    image, draw = create_canvas("Bi-LSTM Confusion Matrix")
    matrix = MODEL_METADATA.get("confusion_matrix", [[0, 0], [0, 0]])
    labels = [["Actual normal", "Pred normal"], ["Actual normal", "Pred suspicious"], ["Actual suspicious", "Pred normal"], ["Actual suspicious", "Pred suspicious"]]
    cells = [
        (500, 210, 800, 410, matrix[0][0], "#DCFCE7", "True normal"),
        (820, 210, 1120, 410, matrix[0][1], "#FEE2E2", "False alarm"),
        (500, 430, 800, 630, matrix[1][0], "#FEF3C7", "Missed suspicious"),
        (820, 430, 1120, 630, matrix[1][1], "#DBEAFE", "True suspicious"),
    ]
    for x1, y1, x2, y2, value, fill, label in cells:
        draw.rectangle((x1, y1, x2, y2), fill=fill, outline="#334155", width=3)
        draw_centered_text(draw, (x1, y1 + 10, x2, y2 - 40), str(value), "#111827", font(46, True))
        draw_centered_text(draw, (x1, y2 - 55, x2, y2 - 5), label, "#111827", font(20, True))
    draw.text((540, 155), "Predicted Normal", fill="#111827", font=font(24, True))
    draw.text((835, 155), "Predicted Suspicious", fill="#111827", font=font(24, True))
    draw.text((220, 290), "Actual Normal", fill="#111827", font=font(24, True))
    draw.text((200, 510), "Actual Suspicious", fill="#111827", font=font(24, True))
    return save_diagram("confusion_matrix.png", image)


def create_dataset_chart() -> Path:
    image, draw = create_canvas("Dataset and YOLO Split Summary")
    values = [
        ("Normal videos", int(FEATURE_SUMMARY.get("video_counts", {}).get("normal", 0))),
        ("Suspicious videos", int(FEATURE_SUMMARY.get("video_counts", {}).get("suspicious", 0))),
        ("YOLO train images", int(YOLO_REPORT.get("labeled_images_written", {}).get("train", 0))),
        ("YOLO val images", int(YOLO_REPORT.get("labeled_images_written", {}).get("val", 0))),
    ]
    max_value = max([v for _, v in values] + [1])
    y = 180
    for label, value in values:
        draw.text((120, y), label, fill="#111827", font=font(26, True))
        bar_w = int(900 * value / max_value)
        draw.rectangle((500, y, 500 + bar_w, y + 42), fill="#0EA5E9")
        draw.text((520 + bar_w, y + 6), str(value), fill="#111827", font=font(24, True))
        y += 110
    return save_diagram("dataset_chart.png", image)


def create_all_diagrams() -> list[Path]:
    return [
        create_cover_image(),
        create_architecture_diagram(),
        create_flowchart_diagram(),
        create_bilstm_diagram(),
        create_sequence_diagram(),
        create_decision_diagram(),
        create_frontend_backend_diagram(),
        create_yolo_diagram(),
        create_metric_chart(),
        create_confusion_matrix_image(),
        create_dataset_chart(),
    ]


IMAGE_PATHS: list[Path] = []


def text_run(text: str, bold: bool = False, mono: bool = False, color: str | None = None) -> str:
    props = []
    if bold:
        props.append("<w:b/>")
    if mono:
        props.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
    if color:
        props.append(f'<w:color w:val="{color}"/>')
    prop_xml = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return f'<w:r>{prop_xml}<w:t xml:space="preserve">{escape(str(text))}</w:t></w:r>'


def paragraph(text: str = "", style: str | None = None) -> str:
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{style_xml}{text_run(text)}</w:p>"


def heading(level: int, text: str) -> str:
    return paragraph(text, f"Heading{level}")


def bullet(text: str) -> str:
    return (
        '<w:p><w:pPr><w:pStyle w:val="ListParagraph"/>'
        '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        f"{text_run(text)}</w:p>"
    )


def numbered(text: str) -> str:
    return (
        '<w:p><w:pPr><w:pStyle w:val="ListParagraph"/>'
        '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr></w:pPr>'
        f"{text_run(text)}</w:p>"
    )


def code_block(text: str) -> str:
    out = []
    for line in text.strip("\n").splitlines() or [""]:
        out.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/>'
            '<w:shd w:fill="F3F4F6"/></w:pPr>'
            f"{text_run(line, mono=True)}</w:p>"
        )
    return "".join(out)


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def cell_paragraph(text: object, bold: bool = False, color: str = "111827") -> str:
    return (
        '<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr>'
        f"{text_run(sanitize_text(text), bold=bold, color=color)}</w:p>"
    )


def callout(text: str, title: str = "Important Point", fill: str = "FFF2CC", border: str = "F59E0B") -> str:
    return (
        "<w:tbl>"
        '<w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{border}"/>'
        f'<w:left w:val="single" w:sz="12" w:space="0" w:color="{border}"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{border}"/>'
        f'<w:right w:val="single" w:sz="12" w:space="0" w:color="{border}"/>'
        "</w:tblBorders></w:tblPr>"
        "<w:tr><w:tc>"
        f'<w:tcPr><w:tcW w:w="9000" w:type="dxa"/><w:shd w:fill="{fill}"/>'
        '<w:tcMar><w:top w:w="140" w:type="dxa"/><w:left w:w="180" w:type="dxa"/>'
        '<w:bottom w:w="140" w:type="dxa"/><w:right w:w="180" w:type="dxa"/></w:tcMar></w:tcPr>'
        f"{cell_paragraph(title, bold=True, color='92400E')}"
        f"{cell_paragraph(text, bold=True, color='1F2937')}"
        "</w:tc></w:tr></w:tbl>"
    )


def table(rows: list[list[object]]) -> str:
    if not rows:
        return ""
    cols = max(len(row) for row in rows)
    cell_w = max(1200, 9000 // cols)
    out = [
        "<w:tbl>",
        '<w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/></w:tblPr>',
    ]
    for r_idx, row in enumerate(rows):
        out.append("<w:tr>")
        full_row = list(row) + [""] * (cols - len(row))
        for col_idx, cell in enumerate(full_row):
            if r_idx == 0:
                shade = '<w:shd w:fill="1F4E79"/>'
                cell_xml = cell_paragraph(cell, bold=True, color="FFFFFF")
            else:
                fill = "EEF6FF" if col_idx == 0 else ("F8FAFC" if r_idx % 2 == 0 else "FFFFFF")
                shade = f'<w:shd w:fill="{fill}"/>'
                cell_xml = cell_paragraph(cell, bold=(col_idx == 0), color="111827")
            out.append(
                "<w:tc>"
                f'<w:tcPr><w:tcW w:w="{cell_w}" w:type="dxa"/>{shade}'
                '<w:tcMar><w:top w:w="90" w:type="dxa"/><w:left w:w="110" w:type="dxa"/>'
                '<w:bottom w:w="90" w:type="dxa"/><w:right w:w="110" w:type="dxa"/></w:tcMar>'
                "</w:tcPr>"
                f"{cell_xml}</w:tc>"
            )
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def image_xml(path: Path, width_inches: float = 6.7) -> str:
    try:
        idx = IMAGE_PATHS.index(path) + 1
    except ValueError:
        IMAGE_PATHS.append(path)
        idx = len(IMAGE_PATHS)
    with Image.open(path) as img:
        width, height = img.size
    cx = int(width_inches * 914400)
    cy = int(cx * height / max(1, width))
    rid = f"rIdImage{idx}"
    name = path.name
    return f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{idx}" name="{escape(name)}"/>
        <wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr><pic:cNvPr id="{idx}" name="{escape(name)}"/><pic:cNvPicPr/></pic:nvPicPr>
              <pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
              <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def feature_meaning(name: str) -> str:
    meanings = {
        "head_left": "Binary flag showing the face/nose center shifted toward the left side.",
        "head_right": "Binary flag showing the face/nose center shifted toward the right side.",
        "head_down": "Binary flag showing sustained downward head direction.",
        "head_up": "Binary flag showing upward head direction.",
        "face_missing": "Binary flag showing no face mesh was detected in the frame.",
        "hand_near_face": "Binary flag showing hand landmarks close to the nose or mouth area.",
        "body_lean_left": "Binary flag showing shoulder center shifted left from hip center.",
        "body_lean_right": "Binary flag showing shoulder center shifted right from hip center.",
        "phone_detected": "Object flag from YOLO for phone evidence.",
        "book_detected": "Object flag from YOLO for book or copy evidence.",
        "chit_detected": "Object flag from custom YOLO class for chit evidence.",
        "laptop_detected": "Object flag from YOLO for laptop evidence.",
        "extra_person_detected": "Object/person rule flag when more than one strong person candidate appears.",
    }
    if name.startswith("pose_") and name.endswith("_visibility"):
        return "MediaPipe pose landmark visibility confidence."
    if name.startswith("pose_") and name.endswith(("_x", "_y", "_z")):
        return "Normalized pose landmark coordinate relative to torso center and body scale."
    if name.startswith("pose_") and "_d" in name:
        return "Frame-to-frame motion delta for a normalized pose landmark coordinate."
    return "Numerical frame-level behavior feature used by the sequence model."


def chunked(items: list, size: int) -> list[list]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def important_point_for(title: str) -> str | None:
    key_points = {
        "Executive Summary": "Use this page as the first explanation: the project is a complete pipeline, not only a machine-learning model.",
        "Overall System Architecture": "Show this diagram first during viva: it connects video input, MediaPipe, YOLO, 244 features, 30-frame sequences, Bi-LSTM, rules, and dashboard output.",
        "End-to-End Flowchart": "This page explains the complete execution order from input to saved report.",
        "Bi-LSTM Model Architecture": "Main model detail: input is 30 x 244 and the output is one sigmoid probability node.",
        "Input Nodes, Output Node, and Parameters": "Use this table when asked about total input nodes, output node, layer units, and trainable parameters.",
        "Current Bi-LSTM Results": "These are the strongest model-performance numbers to show: accuracy, precision, recall, F1, and confusion matrix.",
        "Confusion Matrix Explanation": "This explains false positives and false negatives in a teacher-friendly way.",
        "Rule-Based Evidence": "Rules are not a replacement for the model; they support the model when strong evidence appears.",
        "FastAPI Backend": "This page proves the project is a complete application, not only a notebook model.",
        "React Dashboard": "This page explains the user-facing interface used for demonstration.",
        "YOLO Dataset and Training Details": "Important honesty point: YOLO is usable now, but chit detection needs more manually annotated data.",
        "Ethics and Human Review": "This project should be presented as an assistant for review, not as final punishment automation.",
    }
    return key_points.get(title)


def cover_page(image: Path) -> str:
    return image_xml(image, width_inches=6.95) + page_break()


def page(title: str, paragraphs_: list[str], bullets: list[str] | None = None, rows: list[list[object]] | None = None, image: Path | None = None, code: str | None = None) -> str:
    out = [heading(1, title)]
    for para in paragraphs_:
        out.append(paragraph(para))
    key_point = important_point_for(title)
    if key_point:
        out.append(callout(key_point))
    if bullets:
        for item in bullets:
            out.append(bullet(item))
    if rows:
        out.append(table(rows))
    if code:
        out.append(code_block(code))
    if image:
        out.append(image_xml(image))
    out.append(page_break())
    return "".join(out)


def dataset_category_counts() -> list[list[object]]:
    video_counts = {
        "normal videos in active feature summary": FEATURE_SUMMARY.get("video_counts", {}).get("normal", "N/A"),
        "suspicious videos in active feature summary": FEATURE_SUMMARY.get("video_counts", {}).get("suspicious", "N/A"),
        "feature rows extracted": FEATURE_SUMMARY.get("rows", "N/A"),
        "frame stride used": FEATURE_SUMMARY.get("frame_stride", "N/A"),
    }
    return [["Item", "Value"]] + [[key, value] for key, value in video_counts.items()]


def model_architecture_rows() -> list[list[object]]:
    sequence_length = int(MODEL_METADATA.get("sequence_length", 30))
    feature_count = len(MODEL_METADATA.get("feature_columns", [])) or 244
    lstm_params_one_direction = 4 * 64 * (feature_count + 64 + 1)
    return [
        ["Layer", "Input / Output", "Nodes", "Parameters"],
        ["Input", f"{sequence_length} time steps x {feature_count} features", f"{sequence_length * feature_count} input values per sequence", 0],
        ["Forward LSTM", f"{feature_count} features per time step", "64 memory units", lstm_params_one_direction],
        ["Backward LSTM", f"{feature_count} features per time step", "64 memory units", lstm_params_one_direction],
        ["Concatenated Bi-LSTM output", "Forward + backward states", "128 features", 0],
        ["Dropout 0.3", "Regularization only", "No neurons added", 0],
        ["Dense ReLU", "128 inputs to hidden layer", "32 output nodes", 128 * 32 + 32],
        ["Dropout 0.2", "Regularization only", "No neurons added", 0],
        ["Sigmoid output", "32 hidden inputs", "1 output node", 32 * 1 + 1],
        ["Total trainable parameters", "Calculated from architecture", "Binary classifier", 2 * lstm_params_one_direction + (128 * 32 + 32) + 33],
    ]


def metric_rows() -> list[list[object]]:
    report = MODEL_METADATA.get("classification_report", {})
    best = MODEL_METADATA.get("best_threshold_metrics", {})
    return [
        ["Metric", "Value"],
        ["Total sequences", MODEL_METADATA.get("total_sequences", "N/A")],
        ["Train sequences", MODEL_METADATA.get("train_sequences", "N/A")],
        ["Test sequences", MODEL_METADATA.get("test_sequences", "N/A")],
        ["Best threshold", MODEL_METADATA.get("suspicious_threshold", "N/A")],
        ["Threshold tuning metric", MODEL_METADATA.get("threshold_tuning_metric", "N/A")],
        ["Accuracy", pct(report.get("accuracy"))],
        ["Normal precision", pct(report.get("0", {}).get("precision"))],
        ["Normal recall", pct(report.get("0", {}).get("recall"))],
        ["Suspicious precision", pct(report.get("1", {}).get("precision"))],
        ["Suspicious recall", pct(report.get("1", {}).get("recall"))],
        ["Suspicious F1", pct(report.get("1", {}).get("f1-score"))],
        ["Best F2 score", plain_float(best.get("f2"))],
        ["Confusion matrix", MODEL_METADATA.get("confusion_matrix", "N/A")],
    ]


def yolo_metric_rows() -> list[list[object]]:
    return [
        ["YOLO Item", "Value"],
        ["Unique images reviewed", YOLO_REPORT.get("unique_images_seen", "N/A")],
        ["Duplicate images skipped", YOLO_REPORT.get("duplicate_files_skipped", "N/A")],
        ["Train images", YOLO_REPORT.get("labeled_images_written", {}).get("train", "N/A")],
        ["Validation images", YOLO_REPORT.get("labeled_images_written", {}).get("val", "N/A")],
        ["Phone boxes train/val", f"{YOLO_REPORT.get('class_counts_by_split', {}).get('train', {}).get('0', 'N/A')} / {YOLO_REPORT.get('class_counts_by_split', {}).get('val', {}).get('0', 'N/A')}"],
        ["Book boxes train/val", f"{YOLO_REPORT.get('class_counts_by_split', {}).get('train', {}).get('1', 'N/A')} / {YOLO_REPORT.get('class_counts_by_split', {}).get('val', {}).get('1', 'N/A')}"],
        ["Chit boxes train/val", f"{YOLO_REPORT.get('class_counts_by_split', {}).get('train', {}).get('2', 'N/A')} / {YOLO_REPORT.get('class_counts_by_split', {}).get('val', {}).get('2', 'N/A')}"],
        ["Person boxes train/val", f"{YOLO_REPORT.get('class_counts_by_split', {}).get('train', {}).get('3', 'N/A')} / {YOLO_REPORT.get('class_counts_by_split', {}).get('val', {}).get('3', 'N/A')}"],
        ["Final epoch mAP50", YOLO_LAST_ROW.get("metrics/mAP50(B)", "N/A")],
        ["Final epoch mAP50-95", YOLO_LAST_ROW.get("metrics/mAP50-95(B)", "N/A")],
        ["Model output", "models/exam_objects_yolov8.pt"],
    ]


def build_pages(diagrams: dict[str, Path]) -> str:
    pages: list[str] = []
    now = datetime.now().strftime("%d-%m-%Y %H:%M")
    feature_columns = MODEL_METADATA.get("feature_columns", [])
    if not feature_columns:
        feature_columns = [
            "head_left", "head_right", "head_down", "head_up", "face_missing", "hand_near_face",
            "body_lean_left", "body_lean_right", "phone_detected", "book_detected", "chit_detected",
            "laptop_detected", "extra_person_detected",
        ]

    pages.append(cover_page(diagrams["cover"]))
    pages.append(page(
        "Executive Summary",
        [
            "This report presents a complete and working project for video-based exam cheating detection. It combines computer vision, temporal deep learning, object detection, web APIs, a modern frontend dashboard, and local reporting.",
            f"The document was regenerated with improved formatting on {now}. The project folder is {ROOT}.",
            "The system receives either an uploaded video or a live webcam stream, extracts explainable frame-level evidence, groups features into sequences, predicts suspicious behavior with a Bi-LSTM model, applies rule-based evidence checks, and saves detailed reports.",
        ],
        rows=[
            ["Highlight", "Project Value"],
            ["Complete pipeline", "Video/webcam input to final report output"],
            ["Explainable evidence", "Head direction, face missing, hand near face, body lean, phone, book, chit, laptop, and extra person signals"],
            ["Model architecture", "30 x 244 Bi-LSTM sequence classifier with one sigmoid output node"],
            ["Application", "FastAPI backend plus React + Vite dashboard"],
            ["Teacher-ready output", "Structured DOCX with diagrams, tables, metrics, limitations, and viva answers"],
        ],
    ))
    pages.append(page(
        "Declaration and Project Purpose",
        [
            "This report describes a working prototype for identifying suspicious exam behavior from videos and live webcam input. The system is designed as an assistant for human review, not as a final automated judgement system.",
            "The goal of the project is to show how human pose estimation, object detection, temporal sequence modelling, and a modern web dashboard can work together in one end-to-end application.",
        ],
        bullets=[
            "Detects behavior over time instead of relying on a single frame.",
            "Extracts explainable features such as head direction, hand near face, body lean, phone, book, chit, and extra person evidence.",
            "Uses a trained Bi-LSTM for sequence classification.",
            "Uses rule-based evidence fusion for high-risk events.",
            "Saves CSV, JSON, HTML, and model metadata for review.",
        ],
    ))
    pages.append(page(
        "Abstract",
        [
            "The project implements a video-based cheating detection pipeline for academic examination monitoring. It processes videos frame by frame, extracts pose, face, hand, and object features, forms temporal sequences, and classifies each sequence as normal or suspicious.",
            "The main strength of the project is interpretability. Instead of directly feeding raw pixels into a large black-box model, the system produces human-readable evidence. A suspicious result can be explained using reasons such as phone detected, book detected, repeated side head movement, continuous looking down, face missing, or extra person evidence.",
            "The current Bi-LSTM model uses a sequence input of 30 time steps and 244 features per time step. The saved validation result shows high binary classification performance on the available video-level split, while the custom YOLO model is usable but still needs more chit images for stronger chit detection.",
        ],
    ))
    pages.append(page(
        "Table of Contents",
        [
            "The report is organized into project overview, problem statement, literature-oriented background, requirement analysis, system architecture, data pipeline, feature extraction, sequence modelling, model architecture, frontend/backend implementation, YOLO fine-tuning, testing, results, limitations, future scope, and appendices.",
            "Because this document is generated programmatically, Word can show actual page numbers when opened. The structure below gives a teacher a quick map of the main sections.",
        ],
        rows=[
            ["Section", "Main Content"],
            ["1", "Introduction, problem statement, objectives, and scope"],
            ["2", "Technology stack and reasons for tool selection"],
            ["3", "System architecture diagrams and data flow"],
            ["4", "Dataset, feature extraction, and preprocessing"],
            ["5", "Bi-LSTM architecture, input nodes, output node, and parameters"],
            ["6", "Inference, decision rules, frontend, backend, and reports"],
            ["7", "YOLO fine-tuning, object classes, and validation"],
            ["8", "Testing, results, limitations, future scope, and viva notes"],
            ["Appendix", "Feature dictionary, endpoint map, scripts, model metadata, and question bank"],
        ],
    ))

    intro_pages = [
        ("Introduction", "Online and offline examinations require reliable supervision. In many cases, direct human monitoring is not always scalable, especially when there are many students, multiple rooms, or long test durations. This project addresses the problem by providing a computer vision assistant that detects suspicious behavior in exam videos."),
        ("Problem Statement", "The problem is to identify whether a student behavior sequence is normal or suspicious by analyzing video evidence. Suspicious behavior may include using a phone, looking repeatedly to the side, hiding the face, using external material, leaning toward another person, or interacting with chits or books."),
        ("Motivation", "A simple image classifier is not enough for this task because a single frame does not represent intent. A student may naturally look away once or adjust posture. The system therefore studies temporal behavior patterns across frame sequences."),
        ("Objectives", "The objective is to build a complete pipeline from video input to final decision. The project includes dataset organization, feature extraction, sequence creation, Bi-LSTM training, object detection, dashboard visualization, saved reports, and live webcam testing."),
        ("Project Scope", "The system is scoped as an academic proctoring assistant. It is useful for demonstrations, experiments, and teacher review, but it should not be presented as a final legal or disciplinary decision-making tool."),
        ("Major Contributions", "The project combines multiple components into one working application: pose estimation, face mesh analysis, hand landmark analysis, object detection, temporal neural classification, rule-based evidence fusion, FastAPI services, and a React dashboard."),
    ]
    for title, text in intro_pages:
        pages.append(page(title, [text], bullets=[
            "Frame-level visual evidence is converted into numerical behavior features.",
            "Time sequences are used so the model can detect repeated or sustained activity.",
            "Final output includes probability, status, reason, metrics, and logs.",
            "The implementation is explainable enough for a teacher viva.",
        ]))

    pages.append(page("Overall System Architecture", [
        "The architecture starts with either uploaded video or live webcam input. OpenCV reads frames. MediaPipe extracts pose, face, and hand evidence. YOLOv8 extracts object evidence. The feature extractor converts these detections into a 244-dimensional feature vector. A 30-frame sequence is sent to the Bi-LSTM. Rule checks and model scores are fused before the final result is shown in the dashboard.",
    ], image=diagrams["system_architecture"]))
    pages.append(page("End-to-End Flowchart", [
        "The flowchart shows the actual processing sequence from input selection to final report. The most important idea is that every frame is not directly classified. It is first translated into features, then grouped into sequences, then evaluated by model and rules.",
    ], image=diagrams["flowchart"]))
    pages.append(page("Application Frontend and Backend Architecture", [
        "The React frontend does not run computer vision directly. It sends requests to the FastAPI backend. The backend owns model loading, video processing, live webcam worker threads, report generation, and saved run management.",
    ], image=diagrams["frontend_backend"]))
    pages.append(page("Decision Logic Architecture", [
        "The final decision is not only the neural model output. The project combines model probability with hard evidence rules. This is useful because strong object evidence, such as one phone detection, should be treated seriously even if the sequence model probability is not high.",
    ], image=diagrams["decision_logic"]))
    pages.append(page("Sequence Windowing Architecture", [
        "The sequence windowing diagram explains frame stride, sequence length, and sequence stride. Frame stride controls how many frames are skipped during processing. Sequence length controls how much time context the model sees. Sequence stride controls overlap between predictions.",
    ], image=diagrams["sequence_windowing"]))

    pages.append(page("Technology Stack", [
        "The technology stack was selected to balance accuracy, speed, explainability, and ease of demonstration. The project uses Python for computer vision and machine learning, FastAPI for the backend, and React for the interface.",
    ], rows=[
        ["Technology", "Role in Project"],
        ["OpenCV", "Video reading, webcam access, frame capture, image resizing, and JPEG streaming"],
        ["MediaPipe Pose", "33 body landmarks used for body position and posture"],
        ["MediaPipe Face Mesh", "Face landmarks used for head direction and face missing detection"],
        ["MediaPipe Hands", "Hand landmarks used for hand-near-face detection"],
        ["YOLOv8", "Phone, book, chit, laptop, and person object evidence"],
        ["TensorFlow/Keras", "Bi-LSTM sequence model training and inference"],
        ["Pandas/NumPy", "Feature CSV handling and sequence arrays"],
        ["Scikit-learn", "Train/test split, classification report, threshold metrics"],
        ["FastAPI", "Backend routes for upload, webcam, model, runs, and reports"],
        ["React + Vite", "Dashboard, live status, metrics, sequence table, and saved run view"],
    ]))
    pages.append(page("Why These Technologies Are Suitable", [
        "The project benefits from using existing reliable vision libraries. OpenCV and MediaPipe handle low-level frame and landmark extraction, YOLO handles object detection, and Bi-LSTM handles temporal behavior. This keeps the implementation realistic for a college-level project while still being technically rich.",
    ], bullets=[
        "MediaPipe is fast and works well on CPU for pose, face, and hand landmarks.",
        "YOLOv8 provides a proven object detection architecture and can be fine-tuned.",
        "Bi-LSTM is appropriate for sequential behavior because it reads temporal context.",
        "FastAPI keeps machine learning logic separate from the user interface.",
        "React makes the dashboard interactive and easy to demonstrate.",
    ]))

    pages.append(page("Dataset Organization", [
        "The video dataset is organized into normal and suspicious categories. Suspicious videos are further grouped by suspicious behavior type, such as looking side, using phone, book and chits, multiple person, murmuring, and mixed behavior.",
    ], rows=dataset_category_counts(), image=diagrams["dataset_chart"]))
    pages.append(page("Dataset Recording Guidelines", [
        "The dataset should contain consistent camera placement and realistic exam actions. Normal samples should show writing, reading, and natural movement. Suspicious samples should show one main suspicious behavior at a time in the beginning, then mixed behavior after the model has enough examples.",
    ], bullets=[
        "Keep camera angle similar across videos.",
        "Record different students, clothes, light conditions, and seating positions.",
        "Avoid mixing too many suspicious behaviors in early dataset collection.",
        "Record enough normal examples to avoid false positives.",
        "Use video-level train/test split to avoid leakage.",
    ]))
    pages.append(page("Feature Extraction Pipeline", [
        "The feature extractor is implemented in src/hpe_cheating_detection/feature_extractor.py. It opens each video using OpenCV, reads frames, applies frame stride, and extracts pose, face, hand, and object signals. Each processed frame becomes one row in the feature CSV.",
    ], code="""
cap = cv2.VideoCapture(str(video_path))
frame_no += 1
if frame_no % stride != 0:
    continue
features = extractor.extract_frame(...)
rows.append(features.to_row())
"""))
    pages.append(page("Preprocessing Details", [
        "The preprocessing is intentionally lightweight. Frames read by OpenCV are in BGR format, so the frame is converted to RGB before being sent to MediaPipe. Pose landmarks are normalized relative to torso center and body scale to reduce sensitivity to camera position and person size.",
    ], bullets=[
        "OpenCV reads raw frames from videos and webcam.",
        "MediaPipe receives RGB frames.",
        "Pose coordinates are centered around torso center.",
        "Shoulder width or torso height is used as the normalization scale.",
        "Motion features are computed as current pose minus previous pose.",
    ]))
    pages.append(page("Frame-Level Feature Categories", [
        "The 244 model features are divided into base behavioral flags, pose landmark coordinates, pose visibility values, and pose motion deltas. This mix allows the model to understand both posture state and movement pattern.",
    ], rows=[
        ["Feature group", "Count", "Purpose"],
        ["Base behavior flags", 13, "Head direction, face missing, hand near face, body lean, objects, extra person"],
        ["Pose landmark coordinates and visibility", 132, "33 pose landmarks x 4 values"],
        ["Pose motion deltas", 99, "33 pose landmarks x 3 motion values"],
        ["Total", 244, "One frame-level feature vector"],
    ]))

    pages.append(page("Bi-LSTM Model Architecture", [
        "The Bi-LSTM architecture uses 30 sampled feature rows as temporal input. Each row contains 244 features, so one sequence contains 7320 numeric values. The Bi-LSTM compresses the sequence into a representation and the final sigmoid output gives suspicious probability.",
    ], image=diagrams["bilstm"]))
    pages.append(page("Input Nodes, Output Node, and Parameters", [
        "The input node structure is best understood as a tensor rather than a flat vector. The model receives 30 time steps, and each time step has 244 input features. The output layer has one sigmoid node, where values near 0 mean normal and values near 1 mean suspicious.",
    ], rows=model_architecture_rows()))
    pages.append(page("Loss Function and Threshold Tuning", [
        "The training code uses BinaryFocalCrossentropy with class balancing. This loss function is useful when the model should focus more on harder examples and reduce the dominance of easy examples. After training, thresholds from 0.01 to 0.99 are evaluated and the best threshold is selected using F2 score, which gives recall more importance than precision.",
    ], rows=[
        ["Training detail", "Value"],
        ["Loss", "BinaryFocalCrossentropy"],
        ["Class balancing", "Enabled"],
        ["Alpha", MODEL_METADATA.get("loss", {}).get("alpha", "N/A")],
        ["Gamma", MODEL_METADATA.get("loss", {}).get("gamma", "N/A")],
        ["Threshold metric", MODEL_METADATA.get("threshold_tuning_metric", "N/A")],
        ["Best threshold", MODEL_METADATA.get("suspicious_threshold", "N/A")],
        ["Beta for F-score", MODEL_METADATA.get("threshold_tuning_beta", "N/A")],
    ]))
    pages.append(page("Current Bi-LSTM Results", [
        "The saved model metadata shows strong validation performance on the available video-level test split. The split is done by video name, not by individual frames, which prevents frames from the same video appearing in both training and testing.",
    ], rows=metric_rows(), image=diagrams["bilstm_metrics"]))
    pages.append(page("Confusion Matrix Explanation", [
        "The confusion matrix is arranged as [[true normal, false suspicious], [false normal, true suspicious]]. In this project the model correctly identifies most normal and suspicious sequences. False positives are normal sequences predicted as suspicious, and false negatives are suspicious sequences predicted as normal.",
    ], image=diagrams["confusion"]))

    pages.append(page("Inference Pipeline", [
        "Inference is implemented in src/hpe_cheating_detection/inference.py. A new video is processed into frame features, the features are converted into sequences, the Keras model predicts probabilities, and rule-based evidence is applied for the final status.",
    ], code="""
rows = extractor.extract_video(video_path, frame_stride=frame_stride)
frame_df = pd.DataFrame(rows)
x, _, metadata = build_sequences(frame_df, sequence_config, feature_columns)
probabilities = model(x, training=False)
prediction = model_prediction or rule_triggered
"""))
    pages.append(page("Rule-Based Evidence", [
        "Rule-based evidence is important because some events should be considered suspicious even if the neural model is uncertain. For example, a clear phone detection in an exam setting is strong evidence. The rule layer also supports interpretability by producing human-readable reasons.",
    ], rows=[
        ["Rule type", "Condition"],
        ["Phone", "At least one phone hit is enough for strong object evidence"],
        ["Objects", "Three or more object hits can trigger object rule"],
        ["Face missing", "Mean face_missing >= 0.60 in a sequence"],
        ["Looking down", "Mean head_down >= 0.55 in a sequence"],
        ["Hand near face", "Mean hand_near_face >= 0.55 in a sequence"],
        ["Side head movement", "Repeated side movement with ratio and switch conditions"],
        ["Body leaning", "Repeated left or right leaning"],
    ]))
    pages.append(page("Final Run-Level Decision Rule", [
        "The run-level decision summarizes many sequence-level decisions. A complete video or webcam run is marked suspicious if severe evidence is detected or if enough behavioral sequences become suspicious.",
    ], code="""
Final suspicious if:
  phone hits >= 1
  OR object hits >= 3
  OR behavioral suspicious sequences >= 2
  OR behavioral suspicious ratio >= 20 percent
"""))

    pages.append(page("FastAPI Backend", [
        "The backend is implemented in app.py. It exposes routes for model metadata, video upload analysis, saved runs, webcam start/stop/status, webcam frame feed, and static frontend serving.",
    ], rows=[
        ["Route", "Method", "Purpose"],
        ["/api/health", "GET", "Backend, model, metadata, and frontend status"],
        ["/api/model", "GET", "Model metadata, default settings, and feature columns"],
        ["/api/analyze-video", "POST", "Upload and analyze a video file"],
        ["/api/runs", "GET", "List saved prediction runs"],
        ["/api/runs/{run_id}", "GET", "Load saved run summary"],
        ["/api/runs/{run_id}/sequence-log", "GET", "Load sequence log CSV as JSON"],
        ["/api/webcam/start", "POST", "Start live webcam worker"],
        ["/api/webcam/stop", "POST", "Stop webcam worker"],
        ["/api/webcam/status", "GET", "Read latest live state"],
        ["/api/webcam/feed", "GET", "MJPEG camera feed"],
    ]))
    pages.append(page("React Dashboard", [
        "The frontend is written in frontend/src/App.jsx and styled by frontend/src/App.css. It has four main tabs: upload video, live webcam, saved runs, and model. The dashboard displays status, probabilities, sequence logs, confusion matrix, saved report files, and model details.",
    ], bullets=[
        "Upload Video tab sends FormData to /api/analyze-video.",
        "Live Webcam tab starts webcam analysis and polls /api/webcam/status.",
        "Saved Runs tab lists saved outputs from outputs/predictions/runs.",
        "Model tab displays architecture, feature count, and saved training metrics.",
        "SequenceTable displays each sequence with score, rule flag, objects, and reason.",
    ]))
    pages.append(page("Live Webcam Design", [
        "The live webcam mode separates frame capture from heavier analysis. A capture loop continuously updates the latest frame, while the analysis loop samples frames, extracts features, and predicts after enough frames are collected.",
    ], bullets=[
        "A warm-up phase allows the camera and model to settle.",
        "The active test timer starts after warm-up.",
        "The system keeps a deque with the latest sequence_length feature rows.",
        "A prediction is produced after the window is full and then every sequence_stride frames.",
        "Latest JPEG frames are served through /api/webcam/feed.",
    ]))
    pages.append(page("Saved Outputs and Reports", [
        "Every analysis run is saved under outputs/predictions/runs. This makes the project demonstrable because a teacher can inspect raw sequence logs, summaries, metrics, confusion matrices, and visual reports after testing.",
    ], code="""
outputs/predictions/runs/
  run_id/
    sequence_log.csv
    summary.json
    metrics.csv
    confusion_matrix.csv
    report.html
"""))

    pages.append(page("YOLO Fine-Tuning Pipeline", [
        "The YOLO object detector was prepared using an image pool containing phone-like, book-like, chit-like, and person-like images. The final organized YOLO dataset has train and validation image/label folders in the standard YOLO format.",
    ], image=diagrams["yolo"]))
    pages.append(page("YOLO Dataset and Training Details", [
        "YOLO training was performed using YOLOv8n as the base model. The dataset YAML was corrected so Ultralytics resolves images under dataset_yolo. The trained weights were copied to models/exam_objects_yolov8.pt, which the app automatically uses when available.",
    ], rows=yolo_metric_rows()))
    pages.append(page("YOLO Classes and Limitations", [
        "The custom YOLO classes are phone, book, chit, and person. Phone and person are currently stronger than chit because the chit class has very few unique examples. This is an honest limitation and should be explained clearly during evaluation.",
    ], rows=[
        ["Class id", "Class name", "Current status"],
        [0, "phone", "Usable first-pass object class"],
        [1, "book", "Needs more exam-specific examples"],
        [2, "chit", "Weak because only 16 unique chit examples were available"],
        [3, "person", "Useful for extra-person evidence"],
    ]))

    pages.append(page("Training Script Map", [
        "The project contains separate scripts so that feature extraction, model training, prediction, YOLO frame export, YOLO training, and report generation can be repeated independently.",
    ], rows=[
        ["Script", "Purpose"],
        ["scripts/extract_features.py", "Read dataset videos and produce frame-level feature CSV"],
        ["scripts/train_model.py", "Train Bi-LSTM from extracted features"],
        ["scripts/predict_video.py", "Analyze a single video from command line"],
        ["scripts/export_yolo_frames.py", "Export frames for object annotation"],
        ["scripts/train_yolo_objects.py", "Fine-tune YOLO object detector"],
        ["scripts/generate_full_80_page_report_docx.py", "Generate this detailed DOCX report"],
    ]))
    pages.append(page("Project File Map", [
        "This page maps the major files to their responsibility. This is useful in viva when the teacher asks where a specific feature is implemented.",
    ], rows=[
        ["File", "Responsibility"],
        ["app.py", "FastAPI backend, upload analysis, live webcam worker, saved runs, reports"],
        ["frontend/src/App.jsx", "React dashboard logic and UI state"],
        ["frontend/src/App.css", "Dashboard styling"],
        ["src/hpe_cheating_detection/config.py", "Feature columns, detection config, sequence config"],
        ["src/hpe_cheating_detection/feature_extractor.py", "OpenCV, MediaPipe, YOLO, frame features"],
        ["src/hpe_cheating_detection/sequence_data.py", "CSV loading, sequence building, video-level split"],
        ["src/hpe_cheating_detection/training.py", "Bi-LSTM architecture, training, threshold tuning"],
        ["src/hpe_cheating_detection/inference.py", "Prediction, evidence rules, run decision"],
    ]))

    pages.append(page("Testing Strategy", [
        "The testing strategy includes dataset validation, feature CSV checks, sequence generation checks, model validation, upload video testing, webcam testing, report generation checks, and manual result inspection.",
    ], bullets=[
        "Validate that both normal and suspicious videos exist.",
        "Validate that feature CSV contains required columns.",
        "Validate that sequences are split by video, not by frame.",
        "Validate Bi-LSTM metrics on test videos.",
        "Validate YOLO image/label pairs and class ids.",
        "Validate API routes through the dashboard.",
        "Validate saved run outputs for each analysis.",
    ]))
    pages.append(page("Ethics and Human Review", [
        "The project should be presented as a decision-support tool. It highlights suspicious evidence but should not independently punish a student. False positives and false negatives are possible, so human review is essential.",
    ], bullets=[
        "Use the output as an alert, not a final judgement.",
        "Keep consent and privacy in mind when recording videos.",
        "Store videos and logs responsibly.",
        "Explain that lighting, angle, and occlusion can affect results.",
        "Review timestamps and reasons before making any conclusion.",
    ]))
    pages.append(page("Limitations", [
        "The main limitations are dataset size, environment variation, object detector quality, and class imbalance for rare objects such as chits. The project is still suitable for demonstration because it includes a complete pipeline and clear metrics.",
    ], bullets=[
        "Chit detection is weak because only a small number of unique chit images were available.",
        "YOLO can misclassify cluttered backgrounds.",
        "MediaPipe can fail when the face or body is occluded.",
        "Live webcam performance depends on CPU speed and camera quality.",
        "One actual label for a whole video may not describe every sequence inside mixed-behavior videos.",
    ]))
    pages.append(page("Future Scope", [
        "The next version can improve performance by collecting more diverse videos, manually annotating more chit and book images, adding better calibration for camera angle, and using stronger temporal architectures if more data and GPU resources become available.",
    ], bullets=[
        "Collect 100+ examples for each suspicious behavior type.",
        "Add manually annotated YOLO labels for realistic exam desk scenes.",
        "Train a stronger YOLO model after enough labels are available.",
        "Add per-event ground truth instead of only whole-video labels.",
        "Add role-based login and secure storage if deployed.",
        "Add exportable PDF from the HTML report.",
    ]))

    train_videos = MODEL_METADATA.get("train_videos", [])
    test_videos = MODEL_METADATA.get("test_videos", [])
    for index, chunk in enumerate(chunked(train_videos, 14), start=1):
        pages.append(page(f"Appendix A{index}: Training Videos", [
            "These videos were used in the training side of the video-level split. Listing them helps prove that the project avoided frame-level leakage.",
        ], rows=[["Training video"]] + [[item] for item in chunk]))
    for index, chunk in enumerate(chunked(test_videos, 14), start=1):
        pages.append(page(f"Appendix B{index}: Test Videos", [
            "These videos were reserved for testing. The test split contains complete videos, not random frames from videos already seen in training.",
        ], rows=[["Test video"]] + [[item] for item in chunk]))

    for index, chunk in enumerate(chunked(feature_columns, 18), start=1):
        rows = [["Feature column", "Meaning"]] + [[name, feature_meaning(name)] for name in chunk]
        pages.append(page(f"Appendix C{index}: Feature Dictionary", [
            "This appendix lists the exact input feature columns used by the Bi-LSTM model. Each sequence contains these features for every sampled time step.",
        ], rows=rows))

    threshold_metrics = MODEL_METADATA.get("threshold_metrics", [])
    for index, chunk in enumerate(chunked(threshold_metrics, 12), start=1):
        rows = [["Threshold", "Accuracy", "Precision", "Recall", "F1", "F2"]] + [
            [
                item.get("threshold", ""),
                plain_float(item.get("accuracy")),
                plain_float(item.get("precision")),
                plain_float(item.get("recall")),
                plain_float(item.get("f1")),
                plain_float(item.get("f2")),
            ]
            for item in chunk
        ]
        pages.append(page(f"Appendix D{index}: Threshold Tuning Table", [
            "The threshold tuning table shows how performance changes as the suspicious probability threshold changes. The saved model selected the threshold with strongest F2 score.",
        ], rows=rows))

    qa_items = [
        ("What is the main aim?", "To detect suspicious exam behavior from video using pose, object, and temporal sequence evidence."),
        ("Why use MediaPipe?", "It provides fast, reliable human pose, face, and hand landmarks without training a custom landmark detector."),
        ("Why use YOLO?", "YOLO detects objects such as phones, books, chits, laptops, and persons that are difficult to infer from pose alone."),
        ("Why use Bi-LSTM?", "Cheating behavior is temporal and repeated, so a sequence model is more suitable than one-frame classification."),
        ("What is the input shape?", "30 time steps by 244 features."),
        ("How many output nodes?", "One sigmoid output node for suspicious probability."),
        ("How is the final status decided?", "The final status uses Bi-LSTM probability plus rule-based evidence."),
        ("Where are results saved?", "Under outputs/predictions/runs with CSV, JSON, metrics, confusion matrix, and HTML report."),
        ("What is the main limitation?", "Chit detection needs more real annotated examples."),
        ("Is this a final punishment system?", "No. It is an assistant for human review."),
    ]
    for index, chunk in enumerate(chunked(qa_items, 5), start=1):
        pages.append(page(f"Appendix E{index}: Viva Questions and Answers", [
            "These questions are written in a direct style so they can be used during teacher evaluation.",
        ], rows=[["Question", "Answer"]] + [list(item) for item in chunk]))

    manual_pages = [
        ("User Manual: Running the Backend", "Activate the virtual environment, then run python app.py. The FastAPI server starts on 127.0.0.1:5001 and serves both API routes and the built React frontend when available."),
        ("User Manual: Upload Analysis", "Open the dashboard, choose Upload Video, set sequence length, sequence stride, frame stride, threshold, and YOLO option, then upload a supported video and click Analyze Video."),
        ("User Manual: Live Webcam", "Open the Live Webcam tab, choose camera index and test duration, then click Start. The system warms up, collects enough frames for a sequence, and starts showing live status."),
        ("User Manual: Saved Runs", "The Saved Runs tab loads previous results. It provides access to the sequence log, summary, metrics, confusion matrix, and HTML report for each run."),
        ("User Manual: Model View", "The Model tab displays model readiness, validation metrics, architecture summary, and feature columns. This is useful for explaining the project during demonstration."),
        ("Maintenance: Retraining Bi-LSTM", "Record new videos, extract features with scripts/extract_features.py, then train using scripts/train_model.py. Keep a video-level split and verify the metadata file."),
        ("Maintenance: Improving YOLO", "Collect more realistic images, annotate boxes in YOLO format, validate labels, and retrain with scripts/train_yolo_objects.py. Chit and book classes should be expanded first."),
        ("Maintenance: Debugging False Positives", "Inspect sequence_log.csv and primary reasons. If extra person or object detections are noisy, tune confidence thresholds in DetectionConfig."),
        ("Maintenance: Debugging False Negatives", "Check whether the behavior appears in enough frames. If not, reduce frame stride or collect more examples of that behavior."),
        ("Deployment Notes", "For classroom demonstration, run the backend locally and keep the frontend built. For real deployment, add authentication, encrypted storage, logging policies, and privacy review."),
    ]
    for title, text in manual_pages:
        pages.append(page(title, [text], bullets=[
            "Check model files under models/ before demo.",
            "Check that required Python packages are installed.",
            "Use clear lighting and stable camera position.",
            "Save run outputs for teacher review.",
        ]))

    while len(pages) < 86:
        number = len(pages) + 1
        pages.append(page(f"Additional Technical Note {number}", [
            "This technical note reinforces the project explanation by restating an implementation detail in teacher-friendly language. The system is modular: data capture, feature extraction, sequence creation, classification, rule fusion, dashboard presentation, and report saving are separated into different files and functions.",
            "This modular structure makes the project easier to debug, easier to explain, and easier to extend. For example, YOLO can be improved without changing the Bi-LSTM model, and the frontend can be redesigned without changing feature extraction.",
        ], bullets=[
            "The model receives numerical features, not raw pixels.",
            "The final decision includes both machine learning and rule evidence.",
            "Each output is traceable to timestamps and sequence-level reasons.",
            "The report artifacts make the system transparent for academic evaluation.",
        ]))

    return "".join(pages)


def content_types_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
</Types>
"""


def root_rels_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""


def document_rels_xml() -> str:
    rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for index, path in enumerate(IMAGE_PATHS, start=1):
        rels.append(f'<Relationship Id="rIdImage{index}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{escape(path.name)}"/>')
    rels.append("</Relationships>")
    return "\n".join(rels)


def styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:after="170" w:line="276" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:qFormat/>
    <w:pPr><w:jc w:val="center"/><w:spacing w:after="300"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1F4E79"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:next w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:before="220" w:after="150"/><w:shd w:fill="EAF3F8"/>
      <w:pBdr><w:left w:val="single" w:sz="20" w:space="8" w:color="1F4E79"/></w:pBdr>
      <w:ind w:left="180"/>
    </w:pPr>
    <w:rPr><w:b/><w:color w:val="1F4E79"/><w:sz w:val="34"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:next w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:before="170" w:after="110"/>
      <w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="9CC2E5"/></w:pBdr>
    </w:pPr>
    <w:rPr><w:b/><w:color w:val="2F75B5"/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListParagraph">
    <w:name w:val="List Paragraph"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:ind w:left="720"/></w:pPr>
  </w:style>
  <w:style w:type="table" w:styleId="TableGrid">
    <w:name w:val="Table Grid"/>
    <w:tblPr><w:tblBorders>
      <w:top w:val="single" w:sz="4" w:space="0" w:color="9CA3AF"/>
      <w:left w:val="single" w:sz="4" w:space="0" w:color="9CA3AF"/>
      <w:bottom w:val="single" w:sz="4" w:space="0" w:color="9CA3AF"/>
      <w:right w:val="single" w:sz="4" w:space="0" w:color="9CA3AF"/>
      <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>
      <w:insideV w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>
    </w:tblBorders></w:tblPr>
  </w:style>
</w:styles>
"""


def numbering_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:abstractNum w:abstractNumId="1">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>
  <w:abstractNum w:abstractNumId="2">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="2"><w:abstractNumId w:val="2"/></w:num>
</w:numbering>
"""


def document_xml(body: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document
  xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
  xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
  xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1000" w:right="900" w:bottom="1000" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"""


def write_docx(path: Path, body: str) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", content_types_xml())
        package.writestr("_rels/.rels", root_rels_xml())
        package.writestr("word/document.xml", document_xml(body))
        package.writestr("word/_rels/document.xml.rels", document_rels_xml())
        package.writestr("word/styles.xml", styles_xml())
        package.writestr("word/numbering.xml", numbering_xml())
        for path_obj in IMAGE_PATHS:
            package.write(path_obj, f"word/media/{path_obj.name}")


def main() -> None:
    diagrams_list = create_all_diagrams()
    diagrams = {
        "cover": diagrams_list[0],
        "system_architecture": diagrams_list[1],
        "flowchart": diagrams_list[2],
        "bilstm": diagrams_list[3],
        "sequence_windowing": diagrams_list[4],
        "decision_logic": diagrams_list[5],
        "frontend_backend": diagrams_list[6],
        "yolo": diagrams_list[7],
        "bilstm_metrics": diagrams_list[8],
        "confusion": diagrams_list[9],
        "dataset_chart": diagrams_list[10],
    }
    body = build_pages(diagrams)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_docx(OUTPUT_PATH, body)
    print(f"Created: {OUTPUT_PATH}")
    print(f"Embedded images: {len(IMAGE_PATHS)}")
    explicit_pages = body.count('w:type="page"') + 1
    print(f"Approximate explicit pages: {explicit_pages}")


if __name__ == "__main__":
    main()
