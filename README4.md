# Old Dataset Baseline Results Before Adding New Videos

This file stores the current model results before adding the new dataset videos of around 40 to 45 seconds. Keep this file unchanged after retraining so the old results can be compared clearly with the new results.

Snapshot date:

```text
2026-05-14
```

Source files used for this baseline:

```text
Model: models/cheating_bilstm.keras
Metadata: models/cheating_bilstm.metadata.json
Feature CSV: outputs/features/frame_features.csv
```

## 1. Purpose Of This File

You are going to add more video clips, mostly around 40 to 45 seconds long.

After adding the new dataset and retraining, compare the new model with this old baseline to see:

```text
1. Did accuracy increase or decrease?
2. Did suspicious precision improve or reduce?
3. Did suspicious recall improve or reduce?
4. Did F1-score improve or reduce?
5. Did false negatives reduce?
6. Did false positives increase?
7. Did total sequences increase?
8. Did train/test split remain balanced?
9. Did the model become better at detecting suspicious behavior?
```

## 2. Old Dataset Summary

Current old dataset training summary:

| Item | Old Dataset Value |
|---|---:|
| Total videos | 58 |
| Training videos | 46 |
| Testing videos | 12 |
| Total sequences | 793 |
| Training sequences | 630 |
| Testing sequences | 163 |
| Epochs ran | 9 |

Important sequence settings:

| Setting | Value |
|---|---:|
| Sequence length | 30 |
| Sequence stride | 15 |
| Feature frame stride | 3 |
| Number of features | 11 |
| Input shape | 30 x 11 |
| Suspicious threshold used by metadata | 0.4 |

## 3. Feature Columns Used

The model uses 11 feature columns:

```text
1. head_left
2. head_right
3. head_down
4. head_up
5. face_missing
6. hand_near_face
7. body_lean_left
8. body_lean_right
9. phone_detected
10. book_detected
11. extra_person_detected
```

The Bi-LSTM input shape is:

```text
30 time steps x 11 features
```

So one input sequence contains:

```text
30 x 11 = 330 input values
```

## 4. Old Model Architecture

The old model used this architecture:

```text
Input(shape=(30, 11))
Bidirectional(LSTM(64))
Dropout(0.3)
Dense(32, activation="relu")
Dropout(0.2)
Dense(1, activation="sigmoid")
```

Node/unit summary:

| Layer | Nodes / Units | Purpose |
|---|---:|---|
| Input | 30 x 11 values | Receives feature sequence |
| Forward LSTM | 64 units | Reads sequence from start to end |
| Backward LSTM | 64 units | Reads sequence from end to start |
| Bi-LSTM output | 128 values | Combined temporal representation |
| Dense hidden layer | 32 nodes | Learns higher-level behavior patterns |
| Output layer | 1 node | Gives suspicious probability |

Approximate trainable parameters:

| Layer | Parameters |
|---|---:|
| Bi-LSTM | 38,912 |
| Dense 32 | 4,128 |
| Output layer | 33 |
| Total | 43,073 |

## 5. Main Old Baseline Result

Primary result using threshold `0.4`:

| Metric | Old Dataset Result |
|---|---:|
| Accuracy | 0.8712 |
| Suspicious precision | 0.9839 |
| Suspicious recall | 0.7531 |
| Suspicious F1-score | 0.8531 |
| Macro precision | 0.8929 |
| Macro recall | 0.8704 |
| Macro F1-score | 0.8692 |
| Weighted precision | 0.8924 |
| Weighted recall | 0.8712 |
| Weighted F1-score | 0.8693 |

Important interpretation:

```text
The old model has high suspicious precision, so when it predicts suspicious, it is usually correct.
But suspicious recall is 0.7531, so it still misses some suspicious sequences.
```

## 6. Old Classification Report

Class meaning:

```text
0 = normal
1 = suspicious
```

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal class 0 | 0.8020 | 0.9878 | 0.8852 | 82 |
| Suspicious class 1 | 0.9839 | 0.7531 | 0.8531 | 81 |
| Accuracy |  |  | 0.8712 | 163 |
| Macro average | 0.8929 | 0.8704 | 0.8692 | 163 |
| Weighted average | 0.8924 | 0.8712 | 0.8693 | 163 |

## 7. Old Confusion Matrix

Confusion matrix:

```text
[[81,  1],
 [20, 61]]
```

Meaning:

| Result Type | Count |
|---|---:|
| True normal predicted normal | 81 |
| Normal wrongly predicted suspicious | 1 |
| Suspicious wrongly predicted normal | 20 |
| True suspicious predicted suspicious | 61 |

Common names:

| Metric Name | Value |
|---|---:|
| True Negative | 81 |
| False Positive | 1 |
| False Negative | 20 |
| True Positive | 61 |

Important point:

```text
False negatives = 20
```

This means 20 suspicious test sequences were missed. After adding new data, one goal is to reduce this number.

## 8. Threshold Metrics From Old Model

In the old metadata, thresholds `0.4`, `0.5`, `0.6`, and `0.7` gave the same test result.

| Threshold | Accuracy | Precision | Recall | F1-score | Confusion Matrix |
|---:|---:|---:|---:|---:|---|
| 0.4 | 0.8712 | 0.9839 | 0.7531 | 0.8531 | [[81, 1], [20, 61]] |
| 0.5 | 0.8712 | 0.9839 | 0.7531 | 0.8531 | [[81, 1], [20, 61]] |
| 0.6 | 0.8712 | 0.9839 | 0.7531 | 0.8531 | [[81, 1], [20, 61]] |
| 0.7 | 0.8712 | 0.9839 | 0.7531 | 0.8531 | [[81, 1], [20, 61]] |

## 9. Training Videos In Old Baseline

These videos were used for training in the old baseline:

```text
normal/normal_01.mp4
normal/normal_02.mp4
normal/normal_03.mp4
normal/normal_04.mp4
normal/normal_05.mp4
normal/normal_06.mp4
normal/normal_09.mp4
normal/normal_10.mp4
normal/normal_12.mp4
normal/normal_13.mp4
normal/normal_14.mp4
normal/normal_16.mp4
normal/normal_17.mp4
normal/normal_18.mp4
normal/normal_19.mp4
normal/normal_22.mp4
normal/normal_23.mp4
normal/normal_24.mp4
normal/normal_25.mp4
normal/normal_26.mp4
normal/normal_27.mp4
normal/normal_28.mp4
normal/normal_29.mp4
suspicious/book and chits/suspicious_book_chits_01.mp4
suspicious/book and chits/suspicious_book_chits_02.mp4
suspicious/book and chits/suspicious_book_chits_03.mp4
suspicious/book and chits/suspicious_book_chits_04.mp4
suspicious/looking side/suspicious_looking_side_01.mp4
suspicious/looking side/suspicious_looking_side_02.mp4
suspicious/looking side/suspicious_looking_side_03.mp4
suspicious/looking side/suspicious_looking_side_04.mp4
suspicious/looking side/suspicious_looking_side_05.mp4
suspicious/looking side/suspicious_looking_side_07.mp4
suspicious/looking side/suspicious_looking_side_08.mp4
suspicious/looking side/suspicious_looking_side_09.mp4
suspicious/looking side/suspicious_looking_side_10.mp4
suspicious/moving left right/suspicious_moving_left_right_01.mp4
suspicious/moving left right/suspicious_moving_left_right_02.mp4
suspicious/multiple person/suspicious_multiple_person_01.mp4
suspicious/multiple person/suspicious_multiple_person_02.mp4
suspicious/multiple person/suspicious_multiple_person_03.mp4
suspicious/multiple person/suspicious_multiple_person_04.mp4
suspicious/multiple person/suspicious_multiple_person_05.mp4
suspicious/murmuring/suspicious_murmuring_01.mp4
suspicious/using phone/suspicious_phone_01.mp4
suspicious/using phone/suspicious_phone_03.mp4
```

## 10. Testing Videos In Old Baseline

These videos were used for testing in the old baseline:

```text
normal/normal_07.mp4
normal/normal_08.mp4
normal/normal_11.mp4
normal/normal_15.mp4
normal/normal_20.mp4
normal/normal_21.mp4
suspicious/looking side/suspicious_looking_side_06.mp4
suspicious/looking side/suspicious_looking_side_11.mp4
suspicious/mixed/suspicious_general_01.mp4
suspicious/murmuring/suspicious_murmuring_02.mp4
suspicious/using phone/suspicious_phone_02.mp4
suspicious/using phone/suspicious_phone_04.mp4
```

## 11. Expected Effect Of Adding 40 To 45 Second Videos

Adding more videos should increase the number of generated sequences.

With the current settings:

```text
feature_frame_stride = 3
sequence_length = 30
sequence_stride = 15
```

If videos are around 30 FPS:

```text
1 feature row is created about every 3 raw frames
about 10 feature rows are created per second
```

Approximate sequence count:

| Clip Length | Approx Feature Rows | Approx Sequences |
|---:|---:|---:|
| 40 seconds | 400 | 25 |
| 45 seconds | 450 | 29 |

So every new 40 to 45 second clip may add around:

```text
25 to 29 sequences
```

This is approximate. Actual sequence count depends on FPS, feature extraction, and video length.

## 12. What Should Improve After Adding New Dataset?

Good improvement signs:

```text
1. Suspicious recall increases.
2. Suspicious F1-score increases.
3. False negatives decrease.
4. Accuracy increases or stays stable.
5. False positives do not increase too much.
6. Test performance improves on videos not seen during training.
```

Most important metric for this project:

```text
Suspicious recall
```

Reason:

```text
In cheating detection, missing suspicious behavior is a serious problem.
The old suspicious recall is 0.7531, and false negatives are 20.
After adding more suspicious videos, recall should ideally increase and false negatives should decrease.
```

## 13. Possible Negative Effects After Adding New Dataset

New data can reduce performance if:

```text
1. Labels are incorrect.
2. Suspicious clips contain too much normal behavior.
3. Normal clips accidentally include suspicious behavior.
4. New videos are too similar to each other.
5. Dataset becomes imbalanced.
6. Test videos become harder than old test videos.
7. New long clips create many repeated similar sequences.
```

If accuracy decreases but recall improves, that may still be acceptable depending on project goal.

Example:

```text
Old: high precision, lower recall
New: slightly lower precision, higher recall
```

This can be a good tradeoff if the system catches more suspicious behavior.

## 14. New Result Entry Template

After adding the new dataset and retraining, fill this section with the new metadata values.

```text
New training date:
New total videos:
New training videos:
New testing videos:
New total sequences:
New training sequences:
New testing sequences:
New epochs ran:
New suspicious threshold:
```

New main results:

| Metric | Old Result | New Result | Change |
|---|---:|---:|---:|
| Accuracy | 0.8712 |  |  |
| Suspicious precision | 0.9839 |  |  |
| Suspicious recall | 0.7531 |  |  |
| Suspicious F1-score | 0.8531 |  |  |
| Macro precision | 0.8929 |  |  |
| Macro recall | 0.8704 |  |  |
| Macro F1-score | 0.8692 |  |  |
| Weighted precision | 0.8924 |  |  |
| Weighted recall | 0.8712 |  |  |
| Weighted F1-score | 0.8693 |  |  |
| False positives | 1 |  |  |
| False negatives | 20 |  |  |
| True positives | 61 |  |  |
| True negatives | 81 |  |  |
| Total sequences | 793 |  |  |
| Train sequences | 630 |  |  |
| Test sequences | 163 |  |  |

New confusion matrix:

```text
[[TN, FP],
 [FN, TP]]
```

New interpretation:

```text
Write here whether the new dataset improved detection, reduced missed suspicious cases, or caused more false alarms.
```

## 15. Final Old Baseline Viva Summary

```text
Before adding the new 40 to 45 second video clips, the old Bi-LSTM model was trained on 793 total sequences, with 630 sequences for training and 163 sequences for testing. The old accuracy was 87.12 percent. For the suspicious class, precision was 98.39 percent, recall was 75.31 percent, and F1-score was 85.31 percent. The confusion matrix showed 81 true normal predictions, 1 false suspicious prediction, 20 missed suspicious sequences, and 61 correctly detected suspicious sequences. After adding the new dataset, these values should be compared to check whether the model improves, especially whether suspicious recall increases and false negatives decrease.
```

