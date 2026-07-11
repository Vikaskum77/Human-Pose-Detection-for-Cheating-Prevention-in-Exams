# Dataset, Training, Testing, and Real-World Prediction Explanation

This file explains how the dataset, training, testing, uploaded video, and live webcam parts are connected in this project.

## What Is the Use of the Dataset?

The dataset is used to teach the model what normal and suspicious exam behavior looks like.

Example dataset structure:

```text
dataset/
  normal/
    normal_01.mp4
    normal_02.mp4

  suspicious/
    looking side/
    using phone/
    book and chits/
    multiple person/
    murmuring/
```

Normal videos contain normal exam behavior such as writing, looking at the answer sheet, small natural head movement, and no phone/book/extra person.

Suspicious videos contain behavior such as repeated side-looking, phone usage, book/chit presence, extra person, face missing, or unusual hand movement.

## Why Do We Train the Model?

Before training, the Bi-LSTM model does not know which patterns are normal and which are suspicious.

Training teaches the model using examples from the dataset.

The training flow is:

```text
Dataset videos
  ↓
Extract frames
  ↓
Detect pose, face, hands, and objects
  ↓
Convert each frame into numerical features
  ↓
Group features into sequences
  ↓
Train Bi-LSTM
  ↓
Save trained model
```

The trained model is saved as:

```text
models/cheating_bilstm.keras
```

This saved model is later used for uploaded videos and live webcam testing.

## Why Do We Test the Model?

Testing checks whether the trained model works on videos it has not seen before.

The project splits videos by video name, not by individual frames. This is important because frames from the same video should not appear in both training and testing.

Correct:

```text
Training videos: normal_01.mp4, suspicious_phone_01.mp4
Testing videos:  normal_07.mp4, suspicious_phone_02.mp4
```

Wrong:

```text
Frames from normal_01.mp4 in training
Frames from normal_01.mp4 also in testing
```

Testing gives results such as:

```text
Accuracy
Precision
Recall
F1-score
Confusion matrix
```

These results show how well the model performs on unseen videos.

## How Is This Related to Uploaded Video or Live Webcam?

When we upload a new video or use the live webcam, the model is not trained again.

Instead, the already trained model is loaded and used for prediction.

Real-world prediction flow:

```text
Uploaded video / live webcam
  ↓
Extract frames
  ↓
Extract the same 11 features
  ↓
Create 30-frame sequences
  ↓
Load trained Bi-LSTM model
  ↓
Predict normal or suspicious
  ↓
Show reason, score, event log, and report
```

So the relationship is:

```text
Dataset = used to train and test the model
Trained model = used to predict new uploaded video or webcam input
```

## Simple Example

Training phase:

```text
The model learns from many normal and suspicious videos.
```

Prediction phase:

```text
The webcam or uploaded video is checked using the already trained model.
```

## Teacher-Friendly Explanation

The dataset is used to train and test the Bi-LSTM model. During training, videos are converted into frame-level features and then into sequences so the model learns temporal behavior patterns. After training, the saved model is used for new uploaded videos or live webcam input. The new input goes through the same feature extraction and sequence creation pipeline, but instead of training, the saved model predicts whether the behavior is normal or suspicious.

## Important Point

The project is not a Video CNN system.

It is better described as:

```text
Video-based cheating detection using human pose estimation, object detection, and Bi-LSTM temporal behavior analysis.
```

The system uses:

```text
Video input
  ↓
OpenCV frame extraction
  ↓
MediaPipe Pose / Face Mesh / Hands
  ↓
YOLOv8 object detection
  ↓
Feature extraction
  ↓
Bi-LSTM sequence classification
```

So the Bi-LSTM does not directly learn from raw video pixels. It learns from extracted numerical behavior features.
