from __future__ import annotations

from datetime import datetime
from html import escape
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "Human_Pose_Cheating_Detection_Detailed_Project_Report.docx"
METADATA_PATH = ROOT / "models" / "cheating_bilstm_20260516_180325_all_videos.metadata.json"
FEATURE_SUMMARY_PATH = ROOT / "outputs" / "features" / "frame_features_20260516_180325_all_videos.summary.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


MODEL_METADATA = load_json(METADATA_PATH)
FEATURE_SUMMARY = load_json(FEATURE_SUMMARY_PATH)


def text_run(text: str, bold: bool = False, mono: bool = False) -> str:
    props = []
    if bold:
        props.append("<w:b/>")
    if mono:
        props.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
    prop_xml = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return f"<w:r>{prop_xml}<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r>"


def paragraph(text: str = "", style: str | None = None) -> str:
    prop_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{prop_xml}{text_run(text)}</w:p>"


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
    lines = text.rstrip().splitlines() or [""]
    result = []
    for line in lines:
        result.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/>'
            '<w:shd w:fill="F3F4F6"/></w:pPr>'
            f"{text_run(line, mono=True)}</w:p>"
        )
    return "".join(result)


def table(rows: list[list[str]]) -> str:
    cells_width = 9000 // max(1, len(rows[0]))
    table_xml = [
        "<w:tbl>",
        "<w:tblPr><w:tblStyle w:val=\"TableGrid\"/>"
        "<w:tblW w:w=\"0\" w:type=\"auto\"/></w:tblPr>",
    ]
    for row_index, row in enumerate(rows):
        table_xml.append("<w:tr>")
        for cell in row:
            shade = '<w:shd w:fill="D9EAF7"/>' if row_index == 0 else ""
            table_xml.append(
                "<w:tc>"
                f"<w:tcPr><w:tcW w:w=\"{cells_width}\" w:type=\"dxa\"/>{shade}</w:tcPr>"
                f"{paragraph(str(cell))}</w:tc>"
            )
        table_xml.append("</w:tr>")
    table_xml.append("</w:tbl>")
    return "".join(table_xml)


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def heading(level: int, text: str) -> str:
    return paragraph(text, f"Heading{level}")


def h1(text: str) -> str:
    return heading(1, text)


def h2(text: str) -> str:
    return heading(2, text)


def h3(text: str) -> str:
    return heading(3, text)


def percent(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def model_metric_rows() -> list[list[str]]:
    report = MODEL_METADATA.get("classification_report", {})
    matrix = MODEL_METADATA.get("confusion_matrix", [["N/A", "N/A"], ["N/A", "N/A"]])
    return [
        ["Metric", "Current Project Value"],
        ["Sequence length", str(MODEL_METADATA.get("sequence_length", 30))],
        ["Sequence stride", str(MODEL_METADATA.get("sequence_stride", 15))],
        ["Frame stride", str(MODEL_METADATA.get("feature_frame_stride", 3))],
        ["Suspicious threshold", str(MODEL_METADATA.get("suspicious_threshold", 0.5))],
        ["Total sequences", str(MODEL_METADATA.get("total_sequences", "N/A"))],
        ["Train sequences", str(MODEL_METADATA.get("train_sequences", "N/A"))],
        ["Test sequences", str(MODEL_METADATA.get("test_sequences", "N/A"))],
        ["Test accuracy", percent(report.get("accuracy") if isinstance(report, dict) else None)],
        ["Confusion matrix", str(matrix)],
    ]


def build_document_body() -> str:
    feature_columns = MODEL_METADATA.get(
        "feature_columns",
        [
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
            "extra_person_detected",
        ],
    )
    rows = FEATURE_SUMMARY.get("rows", "N/A")
    normal_count = FEATURE_SUMMARY.get("video_counts", {}).get("normal", "N/A")
    suspicious_count = FEATURE_SUMMARY.get("video_counts", {}).get("suspicious", "N/A")

    body: list[str] = []
    body.append(paragraph("Video-Based Exam Cheating Detection Using Human Pose Estimation and Bi-LSTM", "Title"))
    body.append(paragraph("Detailed Project Documentation and Teacher Viva Guide"))
    body.append(paragraph(f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}"))
    body.append(paragraph("Project folder: C:\\Users\\91931\\Desktop\\NEW_HPE_PROJECT"))
    body.append(page_break())

    body.append(h1("1. Project Overview"))
    body.append(
        paragraph(
            "This project is a working academic prototype for detecting suspicious behavior in examination videos. "
            "It accepts either uploaded videos or live webcam input, extracts human pose, face, hand, and object-based "
            "features, groups frame-level features into time sequences, and uses a trained Bidirectional LSTM model to "
            "classify behavior as normal or suspicious."
        )
    )
    body.append(
        paragraph(
            "The project does not make the final decision from one single image. It observes behavior over multiple frames. "
            "This is important because a single head movement or hand movement may be normal, but repeated or sustained "
            "behavior can be suspicious."
        )
    )

    body.append(h2("1.1 Final System Capabilities"))
    for item in [
        "Upload video analysis through the React + Vite dashboard.",
        "Live webcam analysis through the React + Vite dashboard.",
        "MediaPipe Pose, Face Mesh, and Hands feature extraction.",
        "YOLOv8 object detection for phone, book, and extra person cues.",
        "Bi-LSTM sequence classification using frame-level features.",
        "Rule-based support for strong evidence such as phone/book/extra person/sustained face missing.",
        "Prediction logs, local run folders, summary JSON, CSV output, confusion matrix, metrics, and visual HTML reports.",
        "FastAPI backend that exposes upload, webcam, metadata, and saved-run endpoints.",
    ]:
        body.append(bullet(item))

    body.append(h1("2. Why This Architecture Is Correct"))
    body.append(
        paragraph(
            "The architecture is correct for this project because the model is not trained directly on raw image pixels. "
            "Instead, the system extracts compact behavior features from each frame and sends sequences of those features "
            "to the Bi-LSTM. This keeps the model smaller, easier to train, and easier to explain in a viva."
        )
    )
    body.append(table([
        ["Architecture Block", "Implementation Status", "Main Code Location"],
        ["Video input", "Implemented", "app.py"],
        ["OpenCV video reader", "Implemented", "feature_extractor.py -> extract_video()"],
        ["MediaPipe Pose", "Implemented", "feature_extractor.py -> CheatingFeatureExtractor.__init__()"],
        ["MediaPipe Face Mesh", "Implemented", "feature_extractor.py -> _add_face_features()"],
        ["MediaPipe Hands", "Implemented", "feature_extractor.py -> _add_hand_features()"],
        ["YOLOv8 object detection", "Implemented", "feature_extractor.py -> _add_object_features()"],
        ["Feature extraction", "Implemented", "feature_extractor.py -> FrameFeatures and extract_frame()"],
        ["Sequence builder", "Implemented", "sequence_data.py -> build_sequences()"],
        ["Bi-LSTM model", "Implemented", "training.py -> build_bilstm_model()"],
        ["Output system", "Implemented", "inference.py and app.py"],
    ]))

    body.append(h2("2.1 Overall Architecture Diagram"))
    body.append(code_block("""
Exam Video / Webcam Input
        |
        v
OpenCV Video Reader
        |
        v
Frame-by-frame processing
        |
        +--> MediaPipe Pose ------+
        |                         |
        +--> MediaPipe Face Mesh -+--> Feature Extraction --> Sequence Builder --> Bi-LSTM --> Output
        |                         |                           (30-frame windows)              |
        +--> MediaPipe Hands -----+                                                        |
        |                                                                                  v
        +--> YOLOv8 Object Detection --------------------------------------------> Rule Checks
                                                                                            |
                                                                                            v
                                                                               Alert + log + reason
"""))

    body.append(h2("2.2 Flow Chart"))
    body.append(code_block("""
Start
  |
  v
Select input mode: Upload Video or Live Webcam
  |
  v
Read frames using OpenCV
  |
  v
Convert BGR frame to RGB for MediaPipe
  |
  v
Run Pose, Face Mesh, Hands, and optional YOLO
  |
  v
Convert detections into 11 numerical features
  |
  v
Collect features into 30-frame sequences
  |
  v
Load trained Bi-LSTM model
  |
  v
Predict suspicious probability
  |
  v
Apply threshold and rule-based checks
  |
  v
Show Normal/Suspicious result with reason
  |
  v
Save CSV, JSON, metrics, confusion matrix, and HTML report
  |
  v
End
"""))

    body.append(h1("3. From Scratch Build Steps"))
    body.append(h2("3.1 Step 1: Create Project Structure"))
    body.append(paragraph("The project is organized into application code, reusable source modules, scripts, dataset, models, and outputs."))
    body.append(code_block("""
NEW_HPE_PROJECT/
  app.py
  requirements.txt
  README.md
  dataset/
    normal/
    suspicious/
  models/
  outputs/
    features/
    predictions/
  scripts/
    extract_features.py
    train_model.py
    predict_video.py
    generate_detailed_project_docx.py
  frontend/
    src/
      App.jsx
      App.css
  src/
    hpe_cheating_detection/
      config.py
      feature_extractor.py
      sequence_data.py
      training.py
      inference.py
"""))

    body.append(h2("3.2 Step 2: Install Dependencies"))
    body.append(paragraph("The dependencies are listed in requirements.txt. They include OpenCV, MediaPipe, YOLOv8, TensorFlow/Keras, NumPy, Pandas, Scikit-learn, FastAPI, Uvicorn, and python-multipart. The frontend uses React with Vite."))
    body.append(code_block("""
python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt
"""))

    body.append(h2("3.3 Step 3: Prepare Dataset"))
    body.append(paragraph(f"The current feature extraction summary shows {normal_count} normal videos and {suspicious_count} suspicious videos, producing {rows} frame-level feature rows."))
    body.append(paragraph("Videos are placed under dataset/normal and dataset/suspicious. Suspicious videos can be grouped into subfolders such as using phone, looking side, book and chits, multiple person, and murmuring."))
    body.append(code_block("""
dataset/
  normal/
    normal_01.mp4
  suspicious/
    using phone/
      suspicious_phone_01.mp4
    looking side/
      suspicious_looking_side_01.mp4
"""))

    body.append(h2("3.4 Step 4: Extract Frame Features"))
    body.append(paragraph("The script scripts/extract_features.py iterates through the dataset and calls CheatingFeatureExtractor.extract_video(). Each processed frame becomes one CSV row."))
    body.append(code_block("""
python scripts/extract_features.py --dataset dataset --output outputs/features/frame_features.csv --frame-stride 3
"""))
    body.append(paragraph("Important code locations:"))
    for item in [
        "scripts/extract_features.py -> main(): finds dataset videos and saves CSV.",
        "feature_extractor.py -> iter_dataset_videos(): reads normal and suspicious folders.",
        "feature_extractor.py -> extract_video(): opens video using OpenCV and reads frames.",
        "feature_extractor.py -> extract_frame(): runs MediaPipe and YOLO and returns numerical features.",
    ]:
        body.append(bullet(item))

    body.append(h2("3.5 Step 5: Train Bi-LSTM"))
    body.append(paragraph("The training script loads the feature CSV, builds sequences, splits by video, trains the Bi-LSTM, saves the model, and writes model metadata."))
    body.append(code_block("""
python scripts/train_model.py --features outputs/features/frame_features_20260516_180325_all_videos.csv --model models/cheating_bilstm_20260516_180325_all_videos.keras --threshold 0.5
"""))
    body.append(paragraph("Important code locations:"))
    for item in [
        "scripts/train_model.py -> main(): receives CLI arguments and calls train_from_feature_csv().",
        "training.py -> train_from_feature_csv(): complete training pipeline.",
        "training.py -> build_bilstm_model(): actual Bi-LSTM architecture.",
        "sequence_data.py -> build_sequences(): converts frame rows into 30-frame sequences.",
        "sequence_data.py -> split_by_video(): avoids leakage by splitting entire videos, not individual frames.",
    ]:
        body.append(bullet(item))

    body.append(h2("3.6 Step 6: Test Uploaded Video"))
    body.append(paragraph("Uploaded video testing is handled by the React dashboard, app.py, and inference.py. The API stores the uploaded file temporarily, calls predict_video(), saves the run, and returns output metrics and event logs to the frontend."))
    body.append(code_block("""
python app.py
Open http://127.0.0.1:5001
Upload video
Click Analyze Video
"""))

    body.append(h2("3.7 Step 7: Test Live Webcam"))
    body.append(paragraph("Live webcam testing is handled by the React dashboard and app.py through FastAPI webcam endpoints. It reads the camera, warms up until the first sequence is available, then starts the live test timer."))
    body.append(paragraph("The warm-up is necessary because the Bi-LSTM cannot predict until 30 sampled frame-feature rows are available. The app now starts the test timer after warm-up, so warm-up time is not counted."))

    body.append(h1("4. Preprocessing and Feature Extraction"))
    body.append(h2("4.1 Image Preprocessing"))
    body.append(paragraph("The project uses light image preprocessing. OpenCV reads frames in BGR format, while MediaPipe expects RGB format. Therefore the main preprocessing step is BGR to RGB conversion."))
    body.append(code_block("""
rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
pose_result = self.pose.process(rgb)
face_result = self.face_mesh.process(rgb)
hands_result = self.hands.process(rgb)
"""))
    body.append(paragraph("This code is in feature_extractor.py -> extract_frame(). YOLO receives the original frame and handles its own internal image preparation."))

    body.append(h2("4.2 Feature Preprocessing"))
    body.append(paragraph("The most important preprocessing is converting visual detections into numerical features. Instead of feeding raw images into the Bi-LSTM, the system converts behavior into 0/1 values."))
    body.append(table([["Feature Column", "Meaning"]] + [[name, feature_meaning(name)] for name in feature_columns]))
    body.append(paragraph("These columns are defined in config.py as FEATURE_COLUMNS. The FrameFeatures dataclass in feature_extractor.py stores one frame's features."))

    body.append(h1("5. Sequence Creation"))
    body.append(paragraph("The Bi-LSTM needs sequence data, not individual frames. sequence_data.py groups rows from the feature CSV into fixed-length windows."))
    body.append(code_block("""
Sequence length = 30
Sequence stride = 15
Frame stride = 3

Sequence 1: sampled frames 1  to 30
Sequence 2: sampled frames 16 to 45
Sequence 3: sampled frames 31 to 60
"""))
    body.append(paragraph("Frame stride 3 means only every third real video frame is processed. This improves speed while preserving enough behavior information for the model."))
    body.append(paragraph("Sequence stride 15 means the next sequence starts 15 sampled frames later. This creates overlap between sequences so short suspicious behavior is less likely to be missed."))

    body.append(h1("6. Bi-LSTM Model"))
    body.append(h2("6.1 Where the Bi-LSTM Logic Is Written"))
    body.append(paragraph("The Bi-LSTM architecture is written in training.py -> build_bilstm_model()."))
    body.append(code_block("""
model = Sequential([
    Input(shape=(sequence_length, num_features)),
    Bidirectional(LSTM(64)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
"""))
    body.append(h2("6.2 Why Bi-LSTM Is Used"))
    for item in [
        "Cheating behavior is temporal; it happens over time.",
        "Bi-LSTM can observe the sequence in both forward and backward directions.",
        "It is suitable for patterns like repeated left/right looking, face missing, or hand near face over several frames.",
        "It is much smaller than training a full video CNN on raw pixels.",
    ]:
        body.append(bullet(item))

    body.append(h2("6.3 Why Not Only Single-Frame Detection"))
    body.append(paragraph("Single-frame detection can produce false positives. A student may look left once normally. A temporal model is more reliable because it checks whether behavior continues or repeats."))

    body.append(h2("6.4 Why Not Raw CNN/3D CNN"))
    for item in [
        "A raw CNN/3D CNN needs a much larger dataset.",
        "It needs more GPU power and training time.",
        "It is harder to explain to teachers because features are hidden inside the model.",
        "This project uses interpretable features, so reasons like phone detected or head turned left can be shown.",
    ]:
        body.append(bullet(item))

    body.append(h1("7. Inference and Final Output"))
    body.append(paragraph("Inference is written in inference.py -> predict_video(). This function extracts features from a new video, builds sequences, loads the trained model, predicts suspicious probability, applies rule checks, and returns a result dictionary."))
    body.append(paragraph("The return result includes overall status, maximum suspicious probability, suspicious sequence count, top reasons, sequence predictions, feature columns, and frame stride."))
    body.append(code_block("""
result = {
    "overall_status": "suspicious" or "normal",
    "max_suspicious_probability": score,
    "suspicious_sequences": count,
    "total_sequences": total,
    "top_reasons": reasons,
    "sequence_predictions": rows,
}
"""))

    body.append(h2("7.1 Difference Between model_prediction and prediction"))
    body.append(paragraph("model_prediction is only the Bi-LSTM model's decision. prediction/status is the final system decision after combining the Bi-LSTM with rule-based evidence."))
    body.append(code_block("""
prediction = model_prediction OR rule_triggered
"""))
    body.append(paragraph("Example: if the model says normal but YOLO detects a book repeatedly, rule_triggered becomes true and the final prediction becomes suspicious."))

    body.append(h1("8. Rule-Based Support"))
    body.append(paragraph("Rule checks are implemented in inference.py -> infer_sequence_rule(). They are used for strong evidence such as phone, book, extra person, sustained face missing, continuous looking down, repeated hand near face, repeated side head movement, and repeated body leaning."))
    body.append(paragraph("The extra-person rule was improved to reduce false positives. It now requires stronger confidence and repeated evidence across frames instead of trusting one weak YOLO detection."))

    body.append(h1("9. Dashboard and Live Webcam"))
    body.append(paragraph("The modern dashboard is written in React + Vite under frontend/. app.py is now the FastAPI backend. The UI has upload video, live webcam, saved runs, and model summary sections."))
    body.append(table([
        ["UI Part", "Code Location", "Purpose"],
        ["Tab selection", "frontend/src/App.jsx", "Choose upload, live webcam, saved runs, or model view"],
        ["Upload video", "frontend/src/App.jsx -> file input", "User uploads exam video"],
        ["Analyze Video button", "frontend/src/App.jsx -> /api/analyze-video", "Calls FastAPI backend and predict_video()"],
        ["Live webcam", "app.py -> /api/webcam/start and /api/webcam/feed", "Opens camera and predicts live"],
        ["Event log", "frontend/src/App.jsx -> SequenceTable", "Shows sequence-level predictions"],
        ["Metrics and reports", "app.py helper functions and React result panels", "Shows charts and saves CSV/JSON/HTML"],
    ]))

    body.append(h1("10. Result Saving and Reports"))
    body.append(paragraph("Every upload or live webcam run is saved under outputs/predictions/runs/. Each run folder contains sequence logs, summary data, and visual reports."))
    body.append(code_block("""
outputs/predictions/runs/YYYYMMDD_HHMMSS_live_webcam_webcam_0/
  sequence_log.csv
  summary.json
  metrics.csv
  confusion_matrix.csv
  report.html
"""))
    body.append(paragraph("report.html is the pictorial report. It shows metric bars, prediction distribution, confusion matrix, and suspicious probability timeline."))

    body.append(h1("11. Current Model Results"))
    body.append(table(model_metric_rows()))
    body.append(paragraph("The confusion matrix is in the form [[TN, FP], [FN, TP]]. For the current saved model, the test split was done by video, not by frame. This avoids training/testing leakage."))

    body.append(h1("12. Code Map for Teacher Questions"))
    body.append(table([
        ["Teacher Question", "File to Open", "Function/Area to Show"],
        ["Where is video input taken?", "frontend/src/App.jsx and app.py", "file input and /api/analyze-video"],
        ["Where are frames extracted?", "feature_extractor.py", "extract_video(), VideoCapture, cap.read()"],
        ["Where is preprocessing?", "feature_extractor.py", "extract_frame(), BGR to RGB conversion"],
        ["Where is pose detection?", "feature_extractor.py", "MediaPipe Pose initialization and _add_pose_features()"],
        ["Where is face/head detection?", "feature_extractor.py", "FaceMesh and _add_face_features()"],
        ["Where is hand detection?", "feature_extractor.py", "Hands and _add_hand_features()"],
        ["Where is YOLO used?", "feature_extractor.py", "_add_object_features()"],
        ["Where are features defined?", "config.py", "FEATURE_COLUMNS"],
        ["Where are sequences built?", "sequence_data.py", "build_sequences()"],
        ["Where is Bi-LSTM?", "training.py", "build_bilstm_model()"],
        ["Where is training done?", "training.py", "train_from_feature_csv()"],
        ["Where is prediction done?", "inference.py", "predict_video()"],
        ["Where is final output returned?", "inference.py", "return dictionary in predict_video()"],
        ["Where is dashboard output shown?", "frontend/src/App.jsx", "metrics, timeline, confusion matrix, sequence table"],
        ["Where are reports saved?", "app.py", "save_prediction_run()"],
    ]))

    body.append(h1("13. Why These Technologies Were Selected"))
    body.append(table([
        ["Technology", "Why Used", "Why Not Alternative"],
        ["OpenCV", "Reliable video/webcam frame reading.", "Manual video parsing is unnecessary and error-prone."],
        ["MediaPipe Pose", "Fast body landmarks for posture/leaning.", "Training custom pose model needs large labeled data."],
        ["MediaPipe Face Mesh", "Face landmarks allow head direction and face missing detection.", "Eye gaze tracking needs calibration and high-quality eye images."],
        ["MediaPipe Hands", "Detects hand position near face/mouth.", "Simple skin-color detection fails under lighting changes."],
        ["YOLOv8", "Detects phone, book, and person objects.", "Writing object detector from scratch is too large for this project."],
        ["Bi-LSTM", "Learns behavior over time from frame sequences.", "Single-frame classification creates more false positives."],
        ["React + Vite", "Modern, fast, stable dashboard for upload/live testing and reports.", "Streamlit was replaced to improve UI flexibility and compatibility."],
        ["FastAPI", "Separates backend model execution from the frontend UI.", "A UI-only frontend cannot directly run TensorFlow/OpenCV code."],
        ["CSV/JSON/HTML Reports", "Easy to inspect and explain during viva.", "Database setup is unnecessary for this prototype."],
    ]))

    body.append(h1("14. Limitations and Honest Explanation"))
    for item in [
        "This is a working academic prototype, not a final commercial proctoring system.",
        "Performance depends on camera angle, lighting, video quality, and dataset diversity.",
        "YOLO can occasionally detect false objects in cluttered backgrounds.",
        "Live webcam metrics need the user to select the actual label. If the run contains both normal and suspicious behavior, one label cannot perfectly evaluate every moment.",
        "The system assists human review; it should not be used as the only final cheating judgment.",
    ]:
        body.append(bullet(item))

    body.append(h1("15. Suggested Viva Answers"))
    qa = [
        ["What is your project?", "It is a video-based exam cheating detection prototype using MediaPipe, YOLOv8, and Bi-LSTM temporal sequence analysis."],
        ["Why use Bi-LSTM?", "Because suspicious behavior is temporal. Bi-LSTM learns patterns across sequences of frames instead of judging one frame."],
        ["What is sequence length?", "It is the number of sampled frames grouped together for one model prediction. In this project it is 30."],
        ["What is sequence stride?", "It is how far the next sequence moves forward. Here it is 15, giving overlapping windows."],
        ["What is frame stride?", "It means only every Nth frame is processed. Here frame stride 3 improves speed."],
        ["What is preprocessing?", "Frames are read by OpenCV, converted from BGR to RGB for MediaPipe, detections are converted into numerical features, and features are converted to float32 arrays for Bi-LSTM."],
        ["What is model_prediction?", "It is the Bi-LSTM model's own decision based on probability and threshold."],
        ["What is rule_triggered?", "It indicates whether a rule such as phone/book/extra person detection changed or supported the final suspicious decision."],
        ["Where is output produced?", "inference.py returns the result dictionary, app.py saves reports, and React displays the returned JSON."],
        ["Is the project complete?", "Yes, it is complete as a working academic prototype with training, testing, live demo, logs, metrics, and reports."],
    ]
    body.append(table([["Question", "Quick Answer"]] + qa))

    body.append(h1("16. End-to-End Explanation"))
    body.append(
        paragraph(
            "When a user uploads a video or starts the webcam, OpenCV reads frames. Each frame is converted to RGB for MediaPipe. "
            "MediaPipe Pose finds body landmarks, Face Mesh finds face landmarks for head direction, Hands finds hand landmarks, "
            "and YOLO detects objects such as phone, book, and person. The system converts these detections into 11 numerical features. "
            "Those features are grouped into 30-frame sequences. The Bi-LSTM model predicts suspicious probability for each sequence. "
            "The final system combines model output with rule checks and displays normal or suspicious status with reasons and timestamps. "
            "At the end, results are saved locally as CSV, JSON, metrics, confusion matrix, and an HTML visual report, while the React dashboard displays the same returned data."
        )
    )

    return "".join(body)


def feature_meaning(name: str) -> str:
    meanings = {
        "head_left": "Head appears turned left.",
        "head_right": "Head appears turned right.",
        "head_down": "Head appears looking downward.",
        "head_up": "Head appears looking upward.",
        "face_missing": "Face is not detected in the frame.",
        "hand_near_face": "Hand landmarks are close to nose/mouth area.",
        "body_lean_left": "Upper body leans left compared with hip center.",
        "body_lean_right": "Upper body leans right compared with hip center.",
        "phone_detected": "YOLO detects a cell phone.",
        "book_detected": "YOLO detects a book.",
        "extra_person_detected": "YOLO detects more than one strong person candidate.",
    }
    return meanings.get(name, "Numerical frame-level behavior feature.")


def content_types_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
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
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>
"""


def styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:after="160"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:qFormat/>
    <w:pPr><w:jc w:val="center"/><w:spacing w:after="260"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="34"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:next w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:before="360" w:after="160"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="1F4E79"/><w:sz w:val="30"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:next w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:before="260" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="2F75B5"/><w:sz w:val="26"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:basedOn w:val="Normal"/>
    <w:next w:val="Normal"/>
    <w:qFormat/>
    <w:pPr><w:spacing w:before="200" w:after="100"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="24"/></w:rPr>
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
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>
  <w:abstractNum w:abstractNumId="2">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="2"><w:abstractNumId w:val="2"/></w:num>
</w:numbering>
"""


def document_xml() -> str:
    body = build_document_body()
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1200" w:right="1000" w:bottom="1200" w:left="1000" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"""


def write_docx(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", content_types_xml())
        package.writestr("_rels/.rels", root_rels_xml())
        package.writestr("word/_rels/document.xml.rels", document_rels_xml())
        package.writestr("word/document.xml", document_xml())
        package.writestr("word/styles.xml", styles_xml())
        package.writestr("word/numbering.xml", numbering_xml())


def main() -> None:
    write_docx(OUTPUT_PATH)
    print(f"Created: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
