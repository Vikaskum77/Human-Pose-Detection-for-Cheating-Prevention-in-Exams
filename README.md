# Human Pose Cheating Detection

Video-based exam cheating detection using OpenCV, MediaPipe, YOLOv8, and Bi-LSTM.

This project processes exam videos frame by frame, extracts pose/face/hand/object features, groups those features into time sequences, and trains a Bi-LSTM model to classify behavior as normal or suspicious. The current active model uses MediaPipe pose landmarks, frame-to-frame pose motion, and object evidence.

## Folder Structure

```text
NEW_HPE_PROJECT/
  dataset/
    normal/          # put normal exam videos here
    suspicious/      # put suspicious behavior videos here
  models/            # trained model files
  outputs/
    features/        # generated CSV feature files
    predictions/     # prediction CSV/event logs
  scripts/
    extract_features.py
    train_model.py
    predict_video.py
  src/
    hpe_cheating_detection/
      config.py
      feature_extractor.py
      sequence_data.py
      training.py
      inference.py
  app.py             # FastAPI backend for the React dashboard
  frontend/          # React + Vite dashboard
  requirements.txt
```

## Recommended Python

Use Python 3.10 or 3.11 for best compatibility with TensorFlow and MediaPipe.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset Preparation

Place your recorded videos like this:

```text
dataset/
  normal/
    normal_01.mp4
    normal_02.mp4
  suspicious/
    looking side/
      suspicious_looking_side_01.mp4
    using phone/
      suspicious_phone_01.mp4
```

Normal examples:

- Writing normally
- Looking at paper/screen
- Small natural head movement
- Face visible
- No phone/book/extra person

Suspicious examples:

- Repeated left/right head movement
- Continuous looking down
- Face missing for a long time
- Phone visible
- Book visible in a closed-book exam
- Extra person visible
- Repeated hand movement near face

## 1. Extract Frame Features

```powershell
python scripts/extract_features.py --dataset dataset --output outputs/features/frame_features.csv --frame-stride 3
```

This creates one CSV row per sampled frame. `--frame-stride 3` processes every third frame, which is a practical speed/quality tradeoff for the first training run.

## 2. Train Bi-LSTM

```powershell
python scripts/train_model.py --features outputs/features/frame_features_20260517_landmark_motion.csv --model models/cheating_bilstm_20260516_180325_all_videos.keras --threshold 0.5
```

The trainer splits by video name, not by frame, so frames from the same video do not appear in both train and test.

## 3. Predict a New Video

```powershell
python scripts/predict_video.py --video path\to\exam_video.mp4 --model models/cheating_bilstm_20260516_180325_all_videos.keras
```

Prediction automatically reuses the frame stride saved in the trained model metadata.

## 4. Run Modern Dashboard

```powershell
python app.py
```

Then open:

```text
http://127.0.0.1:5001
```

For React development mode:

```powershell
cd frontend
npm install
npm run dev
```

In development mode the React app calls the API at `http://127.0.0.1:5001`.

The React dashboard lets you upload a video, run webcam tests, see suspicious scores, reasons, timestamps, metrics, saved runs, and event logs.
Inference combines the Bi-LSTM score with rule-based overrides for strong cues such as phone, book, extra person, repeated side looking, sustained face missing, and repeated hand-near-face behavior.

Live webcam mode starts the camera feed immediately, uses a short warm-up before counting test time, and keeps frame capture separate from the heavier MediaPipe/YOLO/Bi-LSTM analysis loop so the preview remains responsive.

## Feature Columns

The model uses frame-level features such as:

```text
head_left
head_right
head_down
head_up
face_missing
hand_near_face
body_lean_left
body_lean_right
phone_detected
book_detected
chit_detected
laptop_detected
extra_person_detected
pose_nose_x / pose_nose_y / pose_nose_z / pose_nose_visibility
pose_nose_dx / pose_nose_dy / pose_nose_dz
...same pose landmark and motion pattern for all 33 MediaPipe pose landmarks
```

The Bi-LSTM receives sequences shaped like:

```text
number_of_sequences x sequence_length x number_of_features
```

Default:

```text
sequence_length = 30 frames
number_of_features = 244
```

Current active model:

```text
model = models/cheating_bilstm_20260516_180325_all_videos.keras
input_shape = 30 x 244
best_threshold = 0.45
accuracy = 97.07%
suspicious_precision = 98.36%
suspicious_recall = 95.74%
confusion_matrix = [[185, 3], [8, 180]]
```

## YOLO Fine-Tuning

The app automatically uses `models/exam_objects_yolov8.pt` when it exists. Until that model is trained from annotated YOLO bounding boxes, object detection falls back to `yolov8n.pt`.

To prepare a YOLO dataset, export frames and annotate phone/book/chit/person boxes:

```powershell
python scripts/export_yolo_frames.py --every-seconds 1 --max-per-video 30
```

Then train:

```powershell
python scripts/train_yolo_objects.py --data dataset_yolo/exam_objects.yaml
```

## Important Note

This system is an assistant for suspicious behavior detection. It should not be treated as a final cheating judgment without human review.
