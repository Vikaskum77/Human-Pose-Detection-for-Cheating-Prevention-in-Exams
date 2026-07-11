# 🎯 Human Pose Detection for Cheating Prevention in Exams

An AI-powered online exam proctoring system that detects suspicious behavior using **Computer Vision**, **Human Pose Estimation**, and **Deep Learning**.

The system analyzes a student's posture, head movements, hand positions, facial visibility, and the presence of unauthorized objects such as mobile phones or books during examinations. Instead of making decisions from a single frame, it studies behavioral patterns across multiple video frames using a Bidirectional LSTM network, making the predictions more reliable.

---

## 📌 Overview

Online examinations have become increasingly common, but ensuring academic integrity remains a major challenge.

This project provides an intelligent monitoring system that automatically detects suspicious activities by combining:

- Human Pose Estimation
- Facial Landmark Detection
- Hand Tracking
- Object Detection
- Temporal Behavior Analysis

The system supports both uploaded videos and live webcam monitoring, helping invigilators identify potential cheating events in real time.

---

## ✨ Features

- ✅ Real-time webcam monitoring
- ✅ Video upload analysis
- ✅ Human pose detection using MediaPipe
- ✅ Object detection using YOLOv8
- ✅ Head movement analysis
- ✅ Face visibility detection
- ✅ Hand-near-face detection
- ✅ Body posture analysis
- ✅ Mobile phone detection
- ✅ Book and paper detection
- ✅ Multiple person detection
- ✅ Temporal behavior analysis using Bi-LSTM
- ✅ Automatic suspicious activity logging
- ✅ Interactive React dashboard
- ✅ FastAPI backend

---

## 🛠️ Tech Stack

### Programming Language

- Python

### Computer Vision

- OpenCV
- MediaPipe

### Deep Learning

- TensorFlow
- Keras
- Bi-LSTM

### Object Detection

- YOLOv8

### Backend

- FastAPI

### Frontend

- React
- Vite

### Data Processing

- NumPy
- Pandas
- Scikit-learn

---

## 🧠 How the System Works

1. Capture video from webcam or uploaded file.
2. Extract frames using OpenCV.
3. Detect human pose using MediaPipe.
4. Detect prohibited objects using YOLOv8.
5. Generate pose and behavioral features.
6. Convert extracted features into temporal sequences.
7. Feed sequences into the Bi-LSTM model.
8. Predict whether the behavior is Normal or Suspicious.
9. Generate logs, reports, and visual analytics.

---

## 📂 Dataset

A custom dataset was created specifically for this project.

| Category | Videos |
|----------|--------|
| Normal Behaviour | 51 |
| Suspicious Behaviour | 51 |
| Total | 102 |

The videos include scenarios such as:

- Normal writing
- Reading questions
- Looking around naturally
- Repeated head turning
- Hidden notes
- Mobile phone usage
- Passing signals
- Unusual body movements

---

## 📊 Model Performance

| Metric | Value |
|---------|--------|
| Test Accuracy | **97.07%** |
| Precision | **98.36%** |
| Recall | **95.74%** |
| F1 Score | **97.04%** |

The model analyzes behavioral patterns across multiple frames instead of relying on individual images, significantly improving detection accuracy.

---

## 📁 Project Structure

```
Human-Pose-Cheating-Detection/

│── backend/
│── frontend/
│── models/
│── dataset/
│── outputs/
│── notebooks/
│── screenshots/
│── README.md
│── requirements.txt
│── LICENSE
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Human-Pose-Cheating-Detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the backend

```bash
python app.py
```

Run the frontend

```bash
npm install
npm run dev
```

---

## 📸 Screenshots

Add screenshots here.

Examples:

- Home Dashboard
- Webcam Detection
- Pose Estimation
- Suspicious Detection
- Detection Timeline
- Result Dashboard

---

## 🎥 Demo

A short demonstration video showing:

- Live webcam monitoring
- Pose estimation
- Object detection
- Suspicious activity detection
- Final prediction

---

## 🔮 Future Improvements

- Eye gaze estimation
- Multi-camera support
- Multi-student examination monitoring
- Audio-based cheating detection
- Cloud deployment
- Mobile application
- Improved low-light performance

---

## 📚 Applications

- Online Examinations
- Smart Classrooms
- Remote Assessment
- Educational Institutions
- AI-based Proctoring Systems
- Academic Integrity Monitoring

---

## 👨‍💻 Authors

**Vikas Kumar**

B.Tech Information Technology

National Institute of Technology Srinagar

---

## ⭐ If you found this project useful, consider giving it a Star. 
