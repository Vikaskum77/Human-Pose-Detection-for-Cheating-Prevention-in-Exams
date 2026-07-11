# Bi-LSTM Input, Nodes, Layers, Dataset, and Video Timing Notes

This note explains how videos are converted into model input, how data moves through the Bi-LSTM nodes/layers, how the output is produced, and what happens when the dataset size or video clip timing changes.

## 1. Important Point

The Bi-LSTM model does not take raw video pixels directly.

The project first converts every video into numerical behavior features. After that, those features are grouped into fixed-size time sequences and passed to the Bi-LSTM.

Simple flow:

```text
Exam video
  -> frames
  -> pose, face, hand, object detection
  -> 11 numerical features per sampled frame
  -> 30-frame feature sequences
  -> Bi-LSTM model
  -> suspicious probability
  -> normal or suspicious result
```

## 2. Feature Input Used By The Model

Each sampled frame is converted into 11 feature values.

The exact feature columns are:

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

Each feature is a numerical value, usually `0` or `1`.

Example for one sampled frame:

```text
[0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
```

This means, for that frame, the student may be looking right and the hand may be near the face.

## 3. Input Shape

The trained model uses:

```text
sequence_length = 30
number_of_features = 11
```

So one input sample has this shape:

```text
30 x 11
```

Meaning:

```text
30 time steps x 11 features per time step
```

Total input values in one sequence:

```text
30 x 11 = 330 values
```

In Keras, when training in batches, the shape is:

```text
batch_size x 30 x 11
```

Example:

```text
16 x 30 x 11
```

This means 16 sequences are passed to the model together in one training batch.

## 4. What Is An Input Node Here?

In this project, the input layer is:

```python
Input(shape=(30, 11))
```

This input layer does not learn anything by itself. It only defines the shape of data entering the model.

You can explain it like this:

```text
At each time step, there are 11 input feature values.
There are 30 time steps in one sequence.
So one sequence contains 330 input values.
```

For viva, a clear answer is:

```text
The input shape is 30 by 11. There are 11 input feature values per frame and 30 time steps per sequence, so one input sample contains 330 values.
```

## 5. Does One Full Video Go Into The Node?

No. A full video does not go directly into the Bi-LSTM.

During preprocessing, each video is converted into many small 30-frame feature sequences.

Example:

```text
normal_01.mp4
  -> sequence 1
  -> sequence 2
  -> sequence 3
  -> ...

suspicious_phone_01.mp4
  -> sequence 1
  -> sequence 2
  -> sequence 3
  -> ...
```

Then all sequences from all videos are combined into one training dataset.

Your current metadata shows:

```text
total_sequences = 793
train_sequences = 630
test_sequences = 163
```

So the model was trained using 630 sequence samples, not 630 full videos.

## 6. Are Videos Trained One By One Or All At Once?

There are two stages:

### Stage 1: Feature Extraction

Videos are processed one by one.

```text
Video 1 -> frames -> features
Video 2 -> frames -> features
Video 3 -> frames -> features
```

The extracted features are saved into a feature CSV.

### Stage 2: Model Training

After features are extracted, the training code groups feature rows by video and creates 30-frame sequences.

Then all created sequences are stacked into arrays:

```text
x = all input sequences
y = all labels
```

After that, training happens on many sequences using batches.

The default training batch size is:

```text
batch_size = 16
```

So during training, the model usually receives 16 sequences at a time:

```text
16 x 30 x 11
```

Clear viva answer:

```text
Videos are processed one by one during feature extraction. But during Bi-LSTM training, all generated sequences from the training videos are combined and trained in batches. The model does not train on one complete video at a time.
```

## 7. How Sequences Are Created

The sequence code uses:

```text
sequence_length = 30
sequence_stride = 15
```

This means:

```text
First sequence:  feature rows 1 to 30
Second sequence: feature rows 16 to 45
Third sequence:  feature rows 31 to 60
```

The window moves forward by 15 feature rows each time.

Because the stride is smaller than the sequence length, sequences overlap.

This overlapping helps the model learn continuous behavior patterns.

## 8. How A Sequence Goes Through The Model

One sequence has 30 time steps.

Each time step has 11 features.

The LSTM reads the sequence like this:

```text
Time step 1  -> 11 features -> LSTM
Time step 2  -> 11 features -> LSTM
Time step 3  -> 11 features -> LSTM
...
Time step 30 -> 11 features -> LSTM
```

The LSTM keeps memory while reading the sequence.

So it can learn patterns such as:

```text
Repeated looking left/right
Continuous looking down
Face missing for many frames
Hand repeatedly near face
Phone detected in the sequence
Book detected in the sequence
Extra person detected
```

## 9. Exact Layers Used

The actual model architecture is:

```python
Input(shape=(sequence_length, num_features))
Bidirectional(LSTM(64))
Dropout(0.3)
Dense(32, activation="relu")
Dropout(0.2)
Dense(1, activation="sigmoid")
```

For your trained model:

```python
Input(shape=(30, 11))
Bidirectional(LSTM(64))
Dropout(0.3)
Dense(32, activation="relu")
Dropout(0.2)
Dense(1, activation="sigmoid")
```

Layer flow:

```text
Input layer
  -> Bi-LSTM layer
  -> Dropout layer
  -> Dense hidden layer
  -> Dropout layer
  -> Output layer
```

## 10. Layer 1: Input Layer

Code:

```python
Input(shape=(30, 11))
```

Purpose:

```text
Accepts 30 time steps.
Each time step has 11 behavior features.
```

Input layer shape:

```text
30 x 11
```

Trainable parameters:

```text
0
```

The input layer only passes data to the next layer.

## 11. Layer 2: Bidirectional LSTM

Code:

```python
Bidirectional(LSTM(64))
```

This is the main temporal learning layer.

It has two LSTM directions:

```text
Forward LSTM:  reads time step 1 -> time step 30
Backward LSTM: reads time step 30 -> time step 1
```

Each direction has:

```text
64 LSTM units
```

So:

```text
Forward units = 64
Backward units = 64
Combined Bi-LSTM output = 128 values
```

Why use Bi-LSTM?

```text
A normal LSTM reads only from past to future.
A Bi-LSTM reads both forward and backward.
This gives better understanding of the full behavior pattern inside the sequence.
```

Example:

If a student looks side only once, it may be normal. But if the student repeatedly looks side across many time steps, the Bi-LSTM can learn that this pattern may be suspicious.

## 12. What Happens Inside An LSTM Unit?

An LSTM unit has memory.

It uses gates to decide what to remember and what to forget.

Main parts:

```text
Input gate  -> decides what new information to store
Forget gate -> decides what old information to remove
Cell state  -> long-term memory
Output gate -> decides what information to send forward
```

Simple explanation:

```text
The LSTM does not judge a single frame alone.
It remembers previous frames and understands the behavior pattern over time.
```

## 13. Layer 3: Dropout 0.3

Code:

```python
Dropout(0.3)
```

Purpose:

```text
Reduces overfitting.
```

During training, it randomly disables 30% of values coming from the Bi-LSTM.

This helps the model avoid memorizing only the training videos.

Important:

```text
Dropout is active during training.
Dropout is not active during prediction.
```

## 14. Layer 4: Dense Hidden Layer

Code:

```python
Dense(32, activation="relu")
```

This layer has:

```text
32 nodes
```

Input to this layer:

```text
128 values from the Bi-LSTM
```

Output from this layer:

```text
32 values
```

Purpose:

```text
Combines the temporal features learned by the Bi-LSTM.
Learns higher-level suspicious behavior patterns.
```

Example patterns:

```text
head_right repeated + hand_near_face
head_down repeated + book_detected
phone_detected in sequence
face_missing for many time steps
extra_person_detected
```

Activation used:

```text
ReLU
```

ReLU means:

```text
Negative values become 0.
Positive values remain active.
```

## 15. Layer 5: Dropout 0.2

Code:

```python
Dropout(0.2)
```

Purpose:

```text
Reduces overfitting after the dense layer.
```

During training, it randomly disables 20% of dense-layer values.

## 16. Layer 6: Output Layer

Code:

```python
Dense(1, activation="sigmoid")
```

This layer has:

```text
1 output node
```

Purpose:

```text
Produces final suspicious probability.
```

The sigmoid activation gives a value between:

```text
0 and 1
```

Example:

```text
0.12 -> mostly normal
0.87 -> mostly suspicious
```

Your trained metadata uses:

```text
suspicious_threshold = 0.4
```

So final model decision is:

```text
probability >= 0.4 -> suspicious
probability < 0.4  -> normal
```

Note: the source default in `SequenceConfig` is `0.70`, but the trained model metadata stores `0.4`. For explaining the current trained model, use the metadata value: `0.4`.

## 17. Node And Unit Summary

```text
Input shape: 30 x 11
Input feature values per time step: 11
Time steps per sequence: 30
Total input values per sequence: 330

Bi-LSTM forward units: 64
Bi-LSTM backward units: 64
Combined Bi-LSTM output: 128

Dense hidden nodes: 32
Output nodes: 1
```

Trainable parameter count:

```text
Bi-LSTM parameters: 38,912
Dense 32 parameters: 4,128
Output layer parameters: 33
Total trainable parameters: 43,073
```

## 18. How Output Comes From Nodes

Step-by-step:

```text
1. A 30 x 11 sequence enters the input layer.
2. The Bi-LSTM reads the sequence forward and backward.
3. The Bi-LSTM produces 128 learned temporal values.
4. Dropout 0.3 is applied during training.
5. The Dense 32 layer combines the 128 values into 32 stronger features.
6. Dropout 0.2 is applied during training.
7. The final Dense 1 sigmoid node converts the result into one probability.
8. The probability is compared with the suspicious threshold.
9. The sequence is classified as normal or suspicious.
```

Example:

```text
Input sequence -> model -> probability 0.82
0.82 >= 0.4
Final result -> suspicious
```

Another example:

```text
Input sequence -> model -> probability 0.18
0.18 < 0.4
Final result -> normal
```

## 19. Labels During Sequence Creation

Each 30-frame sequence receives one label.

The label is calculated from the labels of frames inside that sequence:

```text
label = round(mean(labels in the window))
```

So if most frames in the sequence are suspicious, the sequence becomes suspicious.

If most frames are normal, the sequence becomes normal.

## 20. Train And Test Split

The project splits data by video, not randomly by individual sequence.

This is important because sequences from the same video are very similar.

If sequences from one video appeared in both training and testing, the test result could look better than reality.

The metadata shows:

```text
Train sequences: 630
Test sequences: 163
```

Train videos and test videos are stored separately in:

```text
models/cheating_bilstm.metadata.json
```

## 21. Current Model Performance

From the metadata:

```text
Accuracy: 0.8711
Precision for suspicious class: 0.9839
Recall for suspicious class: 0.7531
F1-score for suspicious class: 0.8531
```

Confusion matrix:

```text
[[81,  1],
 [20, 61]]
```

Meaning:

```text
81 normal sequences correctly predicted as normal
1 normal sequence wrongly predicted as suspicious
20 suspicious sequences wrongly predicted as normal
61 suspicious sequences correctly predicted as suspicious
```

Important interpretation:

```text
The model is very careful when it says suspicious because precision is high.
But it still misses some suspicious sequences because recall is around 0.75.
```

## 22. Effect Of Increasing Dataset Size

Increasing dataset size usually improves the model if the new data is good quality.

Benefits:

```text
1. Model learns more variations of normal behavior.
2. Model learns more variations of suspicious behavior.
3. Overfitting reduces.
4. False negatives can reduce.
5. Suspicious recall can improve.
6. Threshold selection becomes more stable.
7. Model becomes better for new students, new lighting, and new camera angles.
```

In your current model, 20 suspicious test sequences were missed.

Adding more good suspicious videos may help the model learn those patterns better.

Good dataset increase means adding variety:

```text
Different students
Different camera positions
Different lighting
Different backgrounds
Different cheating styles
Different normal exam movements
```

## 23. When Increasing Dataset Can Hurt

More data is not always better.

It can hurt if:

```text
1. Labels are wrong.
2. Suspicious videos contain mostly normal behavior but are labeled suspicious.
3. Normal videos contain suspicious actions but are labeled normal.
4. One class becomes much larger than the other.
5. Same or very similar videos are repeated many times.
6. Train and test videos are not separated properly.
```

Best practice:

```text
More clean and diverse videos are better than many repeated or badly labeled videos.
```

## 24. Effect Of Video Clip Timing

Video clip duration affects how many training sequences can be created.

It does not change the model input shape.

The model input shape remains:

```text
30 x 11
```

A longer video creates more 30-frame sequences.

Your metadata shows:

```text
feature_frame_stride = 3
sequence_length = 30
sequence_stride = 15
```

If the video is around 30 FPS:

```text
feature_frame_stride = 3
```

means the system takes one sampled feature row about every 3 raw frames.

At 30 FPS:

```text
30 raw frames = 1 second
1 feature row every 3 raw frames
about 10 feature rows per second
```

One model sequence has:

```text
30 feature rows
```

So one sequence covers approximately:

```text
30 feature rows / 10 rows per second = 3 seconds
```

The sequence stride is 15 feature rows, so a new sequence starts about every:

```text
15 feature rows / 10 rows per second = 1.5 seconds
```

## 25. 20 Second Clip Vs 43 Second Clip

Approximate calculation at 30 FPS:

For a 20 second clip:

```text
20 seconds x 10 feature rows per second = 200 feature rows
Number of sequences = floor((200 - 30) / 15) + 1
Number of sequences = 12
```

For a 43 second clip:

```text
43 seconds x 10 feature rows per second = 430 feature rows
Number of sequences = floor((430 - 30) / 15) + 1
Number of sequences = 27
```

So:

```text
20 second clip -> about 12 sequences
43 second clip -> about 27 sequences
```

This is approximate because actual FPS may change.

## 26. Are Longer Clips Always Better?

Not always.

A 43 second clip creates more sequences than a 20 second clip, but many sequences may be very similar.

Example:

```text
One 43 second video of the same student in the same position
```

may be less useful than:

```text
Two different 20 second videos with different students and different cheating actions
```

Best idea:

```text
More diverse clips are better than only longer clips.
```

## 27. Problem With Long Suspicious Clips

Suppose a 43 second suspicious video contains only 5 seconds of actual cheating, and the remaining 38 seconds look normal.

If the full video is labeled suspicious, many normal-looking windows may become suspicious-labeled training data.

This can confuse the model.

So suspicious clips should contain enough suspicious behavior, or labels should be carefully prepared.

## 28. Best Clip Timing Recommendation

Good practice:

```text
Use clips long enough to show behavior over time.
Keep suspicious clips focused on the suspicious action.
Add many different clips instead of only making a few clips very long.
Balance normal and suspicious examples.
```

For your current sequence settings, useful clips should have at least enough sampled frames to create 30 feature rows.

At 30 FPS and feature stride 3:

```text
Minimum useful duration is about 3 seconds.
```

But for training quality, clips around 15 to 45 seconds can be useful if they are clean and correctly labeled.

## 29. Final Viva Answer: How My Video Goes To Nodes

You can say:

```text
My video does not directly enter the neural network as pixels. First, the video is processed frame by frame using OpenCV, MediaPipe, and YOLO. For each sampled frame, 11 behavior features are extracted, such as head direction, face missing, hand near face, phone detected, book detected, and extra person detected. These feature rows are grouped into sequences of 30 time steps. Each sequence has shape 30 by 11. During training, all sequences from the training videos are combined and passed to the Bi-LSTM in batches. The Bi-LSTM reads each sequence forward and backward, learns temporal behavior patterns, then passes the learned values to dense layers. The final sigmoid output node gives a suspicious probability, and this probability is compared with the threshold to classify the behavior as normal or suspicious.
```

## 30. Short Summary

```text
Input to model: 30 x 11 feature sequence
Raw video input to model: No
Videos processed one by one: Yes, during feature extraction
Training all at once: Training uses all generated sequences in batches
Bi-LSTM units: 64 forward + 64 backward
Dense hidden layer: 32 nodes
Output layer: 1 sigmoid node
Current trained threshold: 0.4
Total sequences: 793
Train sequences: 630
Test sequences: 163
```

