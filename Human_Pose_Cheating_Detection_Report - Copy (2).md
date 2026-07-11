# Human Pose Detection for Cheating Prevention in Exams

## Project Report

### Proposed Title

**Video-Based Exam Cheating Detection Using Human Pose Estimation and Bi-LSTM**

Alternative title:

**Human Pose-Based Cheating Detection in Examination Videos Using Temporal Behavior Analysis**

---

## 1. Introduction

Cheating during examinations is a serious issue in both physical and online examination environments. Traditional invigilation depends on human supervisors, but manual monitoring becomes difficult when there are many students, multiple cameras, or online examinations. Because of this, computer vision and artificial intelligence can be used to assist in detecting suspicious behavior.

This project proposes a system that analyzes examination videos and detects suspicious cheating behavior using human pose detection, head movement analysis, hand movement analysis, object detection, and temporal behavior detection using Bi-LSTM.

The system does not make a final decision from a single image or single video frame. Instead, it observes the student's behavior over a sequence of frames. This helps the system detect patterns such as repeated side-looking, continuous looking down, face missing for a long time, phone presence, or unusual hand movement.

---

## 2. Existing Work and Real-World Availability

Cheating detection and AI-based proctoring systems already exist in both research and commercial form. Therefore, this project does not claim that cheating detection is a completely new idea.

Existing systems include:

| Category | Example | Description |
|---|---|---|
| Commercial proctoring systems | IntelliProctor, ProctorPlus, ProctorView | These systems monitor online exams using face detection, gaze/head movement, tab switching, object detection, and activity monitoring. |
| Research-based systems | Deep learning-based exam supervision systems | Research papers have proposed systems using face detection, head movement, object detection, and suspicious activity detection. |
| Open-source/student prototypes | GitHub and academic projects | Some projects use OpenCV, MediaPipe, YOLO, or CNN-based approaches for cheating detection. |

Some related real-world and research examples:

- IntelliProctor: https://www.intelliproctor.com/
- ProctorPlus: https://proctorplus.io/
- ProctorView: https://www.proctorview.com/
- Sensors 2022 intelligent exam supervision system: https://www.mdpi.com/1424-8220/22/17/6389
- Scientific Reports 2025 AI-based online exam proctoring using facial landmarks: https://www.nature.com/articles/s41598-025-15486-8
- Tobii eye tracking products: https://www.tobii.com/products

### Novelty of This Project

The idea of cheating detection already exists. However, the novelty of this project is from the implementation point of view.

This project provides a custom implementation that combines:

1. Human pose estimation
2. Head movement analysis
3. Face visibility detection
4. Hand movement analysis
5. Object detection for phones, books, or extra persons
6. Temporal behavior detection using Bi-LSTM
7. Timestamp-based suspicious event logging

The main contribution is not only detecting suspicious activity from one frame, but analyzing behavior patterns over time using video sequences.

Suitable novelty statement:

> Although cheating detection systems already exist, this project presents a custom implementation that focuses on temporal behavior analysis using Bi-LSTM instead of relying only on single-frame detection.

---

## 3. Problem Statement

Many automated cheating detection systems analyze only a single frame or a single moment. This can lead to false alarms.

For example:

- A student may look left once because of a sound.
- A student may look down once to write.
- A student may move their hand near their face normally.

If the system detects cheating from only one frame, it may incorrectly classify normal behavior as suspicious.

Therefore, this project focuses on analyzing the student's behavior over time. A repeated action or long-duration action is more meaningful than a single action.

Example:

```text
Looking left once = may be normal
Looking left and right repeatedly = suspicious
Looking down continuously = suspicious
Phone visible for many frames = suspicious
Face missing for long time = suspicious
```

---

## 4. Objective

The main objective of this project is to develop a video-based cheating detection system that can identify suspicious student behavior during exams.

The system should:

1. Take exam video as input.
2. Extract frames from the video.
3. Detect human pose, face, head direction, and hand movement.
4. Detect suspicious objects such as mobile phones or books.
5. Convert frame-level detections into numerical features.
6. Group consecutive frames into sequences.
7. Use a Bi-LSTM model to classify behavior as normal or suspicious.
8. Generate alerts with reason and timestamp.

---

## 5. Scope of the Project

This project focuses on video-based cheating detection. The input can be:

- Uploaded exam video
- Recorded classroom video
- Webcam recording

The project does not require 3D gaze tracking. Accurate gaze tracking is complex and may require special calibration or eye-tracking hardware. Instead, this project uses:

- Human pose
- Head movement
- Face visibility
- Hand movement
- Object detection
- Temporal behavior analysis

This makes the project realistic and suitable for implementation from scratch.

---

## 6. Important Concepts

### 6.1 Image and Frame

An image is one still picture.

A frame is also one still picture, but it comes from a video.

Therefore:

```text
Frame = Image extracted from a video
```

A video is made of many frames shown very quickly.

Example:

```text
30 FPS video = 30 frames per second
10-second video = 30 x 10 = 300 frames
```

### 6.2 Single-Frame Detection

Single-frame detection means the system looks at only one frame and makes a decision from that frame.

Example:

```text
Frame 10: Student looking left
Decision: Suspicious
```

This is not always reliable because the student may have looked left only once.

### 6.3 Temporal Behavior Detection

Temporal behavior detection means analyzing many frames over time.

Example:

```text
Frame 1: center
Frame 2: left
Frame 3: center
Frame 4: right
Frame 5: left
Frame 6: right
```

This pattern shows repeated side-looking, which is more suspicious than one single glance.

### 6.4 Bi-LSTM

Bi-LSTM means Bidirectional Long Short-Term Memory.

It is a deep learning model used for sequence data. It can learn patterns over time.

In this project, Bi-LSTM is used to analyze frame sequences and detect suspicious behavior.

---

## 7. Proposed System

The proposed system takes an exam video as input and processes it frame by frame. For every frame, the system extracts pose, face, hand, and object-related features. These features are then grouped into sequences and passed to a Bi-LSTM model for final classification.

The output of the system is:

```text
Normal
```

or

```text
Suspicious
```

The system also provides:

- Timestamp
- Suspicious reason
- Confidence score
- Event log

---

## 8. System Flowchart

```text
Start
  ↓
Upload / Select Exam Video
  ↓
Read Video Using OpenCV
  ↓
Extract Frames One by One
  ↓
Preprocess Frame
Resize, normalize, convert color
  ↓
Apply Detection Modules
  ├── MediaPipe Pose
  ├── MediaPipe Face Mesh
  ├── MediaPipe Hands
  └── YOLOv8 Object Detection
  ↓
Extract Frame-Level Features
  ├── Head direction
  ├── Face visibility
  ├── Body posture
  ├── Hand position
  ├── Phone/book detection
  ├── Multiple person detection
  └── Face missing detection
  ↓
Store Features for Each Frame
  ↓
Create Sequence of Frames
Example: 30 or 60 frames
  ↓
Send Sequence to Bi-LSTM Model
  ↓
Predict Behavior
Normal / Suspicious
  ↓
Generate Alert and Log
  ↓
Show Output Dashboard
  ↓
End
```

---

## 9. System Architecture

```text
                ┌──────────────────────┐
                │   Exam Video Input    │
                │   MP4 / Webcam Video  │
                └───────────┬──────────┘
                            ↓
                ┌──────────────────────┐
                │ OpenCV Video Reader   │
                │ Extracts frames       │
                └───────────┬──────────┘
                            ↓
       ┌────────────────────┼────────────────────┐
       ↓                    ↓                    ↓
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ MediaPipe    │     │ MediaPipe    │     │ YOLOv8       │
│ Pose         │     │ Face / Hands │     │ Object Detect│
└──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       ↓                    ↓                    ↓
       └────────────────────┼────────────────────┘
                            ↓
                ┌──────────────────────┐
                │ Feature Extraction    │
                │ Convert into numbers  │
                └───────────┬──────────┘
                            ↓
                ┌──────────────────────┐
                │ Sequence Builder      │
                │ 30+ frame sequence    │
                └───────────┬──────────┘
                            ↓
                ┌──────────────────────┐
                │ Bi-LSTM Model         │
                │ Learns behavior over  │
                │ time                  │
                └───────────┬──────────┘
                            ↓
                ┌──────────────────────┐
                │ Output System         │
                │ Alert + log + reason  │
                └──────────────────────┘
```

---

## 10. Modules Used in the Project

### 10.1 OpenCV

OpenCV is used for video processing.

Why we use it:

- To read the input video
- To extract frames
- To resize and preprocess frames
- To display or save output video

How we use it:

```text
Input video → OpenCV → Frames
```

Example:

```python
import cv2

cap = cv2.VideoCapture("exam_video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    # process frame here

cap.release()
```

### 10.2 MediaPipe Pose

MediaPipe Pose is used to detect body landmarks.

It detects points such as:

- Shoulder
- Elbow
- Wrist
- Hip
- Knee
- Body posture

Why we use it:

- To understand student body posture
- To detect leaning left or right
- To detect abnormal body movement
- To identify hand position with respect to body

### 10.3 MediaPipe Face Mesh

MediaPipe Face Mesh is used to detect face landmarks.

Why we use it:

- To detect whether the face is visible
- To estimate head direction
- To detect head left, right, up, or down

Possible outputs:

```text
HEAD_CENTER
HEAD_LEFT
HEAD_RIGHT
HEAD_UP
HEAD_DOWN
FACE_MISSING
```

### 10.4 MediaPipe Hands

MediaPipe Hands is used to detect hand landmarks.

Why we use it:

- To track hand movement
- To detect hand near face
- To detect hand below desk
- To identify unusual hand movement

### 10.5 YOLOv8

YOLOv8 is used for object detection.

Why we use it:

- To detect mobile phone
- To detect book
- To detect extra person

Important classes:

```text
cell phone
book
person
```

Example suspicious conditions:

```text
If phone detected → suspicious
If more than one person detected → suspicious
If book detected in closed-book exam → suspicious
```

### 10.6 Feature Extraction

Feature extraction converts visual information into numbers.

Example features:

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
extra_person_detected
```

Example feature vector:

```text
[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

Meaning:

```text
head_left = yes
all other features = no
```

### 10.7 Sequence Builder

The sequence builder groups consecutive frame features.

Example:

```text
Sequence length = 30 frames
```

If the video is 30 FPS:

```text
30 frames = around 1 second
```

One sequence:

```text
Frame 1 features
Frame 2 features
Frame 3 features
...
Frame 30 features
```

### 10.8 Bi-LSTM Model

Bi-LSTM is used to analyze frame sequences.

Why we use it:

- Cheating behavior is usually repeated over time.
- A single frame may not be enough.
- Bi-LSTM can learn time-based behavior patterns.

Example:

```text
Looking left once = normal
Looking left/right repeatedly = suspicious
Looking down continuously = suspicious
Phone visible across frames = suspicious
```

---

## 11. Why Gaze Is Not Required in This Project

Gaze means where a person is looking using eye direction.

Accurate gaze detection can be difficult because it may require:

- High-quality face image
- Eye calibration
- Special eye-tracking hardware
- Controlled lighting
- Clear eye visibility

Therefore, this project can be implemented without gaze detection.

Instead of gaze, the system uses:

- Head direction
- Face visibility
- Body posture
- Hand movement
- Object detection
- Temporal behavior detection

Teacher explanation:

> We are not using gaze detection because accurate gaze estimation is complex and may require special calibration. Instead, our system uses human pose, head direction, hand movement, face visibility, and object detection. These features are extracted from each video frame and analyzed over time using Bi-LSTM to detect suspicious exam behavior.

---

## 12. Input and Processing

The input is an exam video.

Example:

```text
exam_video.mp4
```

The system reads the video using OpenCV and extracts frames.

Example:

```text
Video = Frame 1 + Frame 2 + Frame 3 + ... + Frame N
```

Each frame is processed like an image.

For each frame:

```text
Frame → MediaPipe Pose
Frame → MediaPipe Face Mesh
Frame → MediaPipe Hands
Frame → YOLOv8
```

Then features are generated:

```text
Frame 1 → [0,0,0,0,0,0,0,0,0,0,0]
Frame 2 → [1,0,0,0,0,0,0,0,0,0,0]
Frame 3 → [1,0,0,0,0,0,0,0,0,0,0]
...
```

Then the features are grouped:

```text
Frames 1 to 30 → Sequence 1
Frames 31 to 60 → Sequence 2
Frames 61 to 90 → Sequence 3
```

---

## 13. Dataset Preparation

The dataset should contain two main classes:

```text
normal
suspicious
```

Example folder structure:

```text
dataset/
  normal/
    normal_01.mp4
    normal_02.mp4
    normal_03.mp4

  suspicious/
    suspicious_01.mp4
    suspicious_02.mp4
    suspicious_03.mp4
```

Normal behavior examples:

- Student looking at paper/screen
- Small natural head movement
- Writing normally
- Face visible
- No phone visible
- No extra person

Suspicious behavior examples:

- Repeated left/right head movement
- Looking down continuously
- Mobile phone visible
- Extra person visible
- Face missing for long time
- Hand movement near face repeatedly

---

## 14. Training Process

Training is done using labeled video data.

The process:

```text
Exam Videos
   ↓
Extract Frames
   ↓
Apply MediaPipe + YOLO
   ↓
Extract Features Per Frame
   ↓
Save Features in CSV
   ↓
Create Sequences
   ↓
Train Bi-LSTM
```

Each frame is converted into a row of features.

Example CSV:

```csv
video_name,frame_no,head_left,head_right,head_down,head_up,face_missing,hand_near_face,body_lean_left,body_lean_right,phone_detected,book_detected,extra_person,label
normal_01.mp4,1,0,0,0,0,0,0,0,0,0,0,0,0
normal_01.mp4,2,0,0,0,0,0,0,0,0,0,0,0,0
suspicious_01.mp4,1,1,0,0,0,0,0,0,0,0,0,0,1
suspicious_01.mp4,2,1,0,0,0,0,0,0,0,0,0,0,1
```

Label:

```text
0 = normal
1 = suspicious
```

Bi-LSTM input shape:

```text
number_of_sequences × sequence_length × number_of_features
```

Example:

```text
X shape = (1000, 30, 11)
y shape = (1000,)
```

This means:

- 1000 sequences
- 30 frames per sequence
- 244 features per frame, including pose landmarks, pose motion, and object evidence

---

## 15. Testing Process

Testing is done on videos that were not used during training.

Important rule:

Do not mix frames from the same video into both training and testing.

Correct:

```text
Training videos:
normal_01.mp4
normal_02.mp4
suspicious_01.mp4

Testing videos:
normal_03.mp4
suspicious_03.mp4
```

Wrong:

```text
Frames from normal_01.mp4 in training
Frames from normal_01.mp4 also in testing
```

Testing flow:

```text
New Video
  ↓
Extract Frames
  ↓
Extract Features
  ↓
Create Sequences
  ↓
Bi-LSTM Prediction
  ↓
Normal / Suspicious
```

Evaluation metrics:

| Metric | Meaning |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | How many suspicious alerts were actually correct |
| Recall | How many actual suspicious cases were detected |
| F1-score | Balance between precision and recall |
| Confusion matrix | Shows correct and incorrect predictions |

For cheating detection, recall is important because the system should avoid missing suspicious behavior.

---

## 16. Bi-LSTM Model Design

Example model:

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout

model = Sequential([
    Bidirectional(LSTM(64), input_shape=(30, 11)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

Here:

```text
30 = number of frames in one sequence
244 = number of features per frame
```

Output:

```text
0 = normal
1 = suspicious
```

or:

```text
Suspicious probability = 0.87
```

Decision rule:

```text
If suspicious probability > 0.7:
    Mark as suspicious
Else:
    Mark as normal
```

---

## 17. Output Dashboard

The dashboard should show:

- Uploaded video
- Current prediction
- Suspicious score
- Detected reason
- Timestamp
- Event log
- Screenshot evidence if needed

Example output:

```text
Time: 00:02:15
Status: Suspicious
Reason: Repeated left/right head movement
Confidence: 87%
```

Example event log:

```text
00:01:10 - Normal
00:01:25 - Suspicious: repeated side head movement
00:02:05 - Suspicious: phone detected
00:03:12 - Suspicious: face missing for long duration
```

---

## 18. Recommended Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Video processing | OpenCV |
| Pose detection | MediaPipe Pose |
| Face/head detection | MediaPipe Face Mesh |
| Hand detection | MediaPipe Hands |
| Object detection | YOLOv8 |
| Deep learning | TensorFlow/Keras |
| Temporal model | Bi-LSTM |
| Dashboard | Streamlit or Flask |
| Data storage | CSV or SQLite |

Recommended beginner-friendly stack:

```text
Python + OpenCV + MediaPipe + YOLOv8 + TensorFlow/Keras + Streamlit
```

---

## 19. Implementation Steps

### Step 1: Video Input

Allow the user to upload or select an exam video.

### Step 2: Frame Extraction

Use OpenCV to read the video and extract frames.

### Step 3: Pose Detection

Use MediaPipe Pose to detect body landmarks.

### Step 4: Face and Head Detection

Use MediaPipe Face Mesh to detect face landmarks and estimate head direction.

### Step 5: Hand Detection

Use MediaPipe Hands to detect hand position and movement.

### Step 6: Object Detection

Use YOLOv8 to detect phones, books, and extra persons.

### Step 7: Feature Extraction

Convert detected information into numerical features.

### Step 8: Dataset Creation

Save frame-level features and labels into CSV files.

### Step 9: Sequence Creation

Group consecutive frames into fixed-size sequences such as 30 or 60 frames.

### Step 10: Model Training

Train Bi-LSTM on labeled sequences.

### Step 11: Model Testing

Test the trained model on unseen videos.

### Step 12: Dashboard and Logs

Display predictions, suspicious reasons, confidence score, and timestamps.

---

## 20. Final Explanation for Teacher

> Our project takes an examination video as input and extracts frames using OpenCV. Each frame is analyzed using MediaPipe for human pose, face, head movement, and hand landmarks. YOLOv8 is used to detect suspicious objects such as mobile phones, books, or extra persons. These frame-level detections are converted into numerical features. Instead of deciding cheating from a single frame, we group consecutive frames into sequences and pass them to a Bi-LSTM model. The Bi-LSTM analyzes behavior over time and detects suspicious patterns such as repeated side head movement, continuous looking down, phone presence, or face missing. Finally, the system shows alerts with timestamp and reason.

---

## 21. Why This Project Is Strong

This project is strong because:

1. It uses video input instead of static images.
2. It detects human pose and movement.
3. It uses object detection for phones and extra persons.
4. It avoids depending only on gaze detection.
5. It analyzes behavior over time using Bi-LSTM.
6. It reduces false positives compared to single-frame detection.
7. It gives practical output using alerts and logs.

Main project contribution:

> The main contribution of this project is temporal behavior detection using Bi-LSTM, where suspicious activities are identified from patterns over time rather than from a single frame.

---

## 22. Conclusion

This project proposes a practical AI-based system for detecting suspicious behavior during examinations. The system uses OpenCV to process video, MediaPipe to extract human pose, face, and hand landmarks, YOLOv8 to detect suspicious objects, and Bi-LSTM to analyze behavior over time.

The project does not claim to invent cheating detection for the first time. Instead, it provides an implementation-focused contribution by combining pose-based features, object detection, and temporal sequence learning for exam monitoring.

By analyzing frame sequences instead of isolated frames, the system can better identify repeated or long-duration suspicious behavior, making it more reliable than simple frame-by-frame detection.
