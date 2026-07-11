# Evaluation Metrics Explanation

This file explains the evaluation terms used in this project:

```text
Confusion matrix
Accuracy
Precision
Recall
F1-score
```

These metrics are used to understand how well the cheating detection model is performing.

## 1. What Is a Confusion Matrix?

A confusion matrix is a table that compares:

```text
Actual label vs Predicted label
```

In this project, there are two classes:

```text
Normal
Suspicious
```

So the confusion matrix looks like this:

```text
                    Predicted Normal     Predicted Suspicious
Actual Normal              TN                    FP
Actual Suspicious          FN                    TP
```

## 2. Meaning of TN, FP, FN, TP

### True Negative (TN)

Actual behavior is normal, and the model also predicts normal.

```text
Actual: Normal
Predicted: Normal
Result: Correct
```

Example:

```text
A student is writing normally, and the system says normal.
```

### False Positive (FP)

Actual behavior is normal, but the model predicts suspicious.

```text
Actual: Normal
Predicted: Suspicious
Result: Wrong alert
```

Example:

```text
A student is looking normally at the screen, but the system says suspicious.
```

This is also called a false alarm.

### False Negative (FN)

Actual behavior is suspicious, but the model predicts normal.

```text
Actual: Suspicious
Predicted: Normal
Result: Missed suspicious behavior
```

Example:

```text
A student is using a phone, but the system says normal.
```

This is risky because suspicious behavior is missed.

### True Positive (TP)

Actual behavior is suspicious, and the model also predicts suspicious.

```text
Actual: Suspicious
Predicted: Suspicious
Result: Correct
```

Example:

```text
A student is using a phone, and the system says suspicious.
```

## 3. Accuracy

Accuracy tells how many total predictions were correct.

Formula:

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Simple meaning:

```text
Out of all predictions, how many were correct?
```

Example:

```text
If 100 sequences are tested and 87 are correct:
Accuracy = 87 / 100 = 87%
```

Accuracy is useful, but it is not enough alone. In cheating detection, recall and precision are also important.

## 4. Precision

Precision tells how many suspicious alerts were actually correct.

Formula:

```text
Precision = TP / (TP + FP)
```

Simple meaning:

```text
When the system says suspicious, how often is it correct?
```

High precision means fewer false alarms.

Example:

```text
If the system gives 10 suspicious alerts and 8 are actually suspicious:
Precision = 8 / 10 = 80%
```

In this project:

```text
High precision means the system does not wrongly blame normal behavior too often.
```

## 5. Recall

Recall tells how many actual suspicious cases were detected.

Formula:

```text
Recall = TP / (TP + FN)
```

Simple meaning:

```text
Out of all real suspicious cases, how many did the system catch?
```

High recall means fewer missed suspicious cases.

Example:

```text
If there are 10 actual suspicious sequences and the system detects 7:
Recall = 7 / 10 = 70%
```

In this project:

```text
High recall means the system catches most cheating-like behavior.
```

## 6. F1-Score

F1-score is the balance between precision and recall.

Formula:

```text
F1-score = 2 * (Precision * Recall) / (Precision + Recall)
```

Simple meaning:

```text
F1-score gives one combined score for precision and recall.
```

It is useful when both false alarms and missed suspicious behavior matter.

Example:

```text
Precision = 80%
Recall = 70%

F1-score = 2 * (0.80 * 0.70) / (0.80 + 0.70)
         = 0.7466
         = 74.66%
```

## 7. Which Metric Is Most Important for This Project?

For cheating detection:

```text
Recall is important because the system should not miss suspicious behavior.
Precision is also important because the system should not falsely mark normal students as suspicious.
F1-score is useful because it balances both.
```

So a good model should have:

```text
Good precision
Good recall
Good F1-score
```

## 8. Example Confusion Matrix

Example:

```text
                    Predicted Normal     Predicted Suspicious
Actual Normal              81                     1
Actual Suspicious          20                    61
```

Meaning:

```text
TN = 81
FP = 1
FN = 20
TP = 61
```

Explanation:

```text
81 normal sequences were correctly predicted as normal.
1 normal sequence was wrongly predicted as suspicious.
20 suspicious sequences were wrongly predicted as normal.
61 suspicious sequences were correctly predicted as suspicious.
```

From this:

```text
Accuracy = (81 + 61) / (81 + 1 + 20 + 61)
         = 142 / 163
         = 87.1%
```

```text
Precision = 61 / (61 + 1)
          = 98.4%
```

```text
Recall = 61 / (61 + 20)
       = 75.3%
```

```text
F1-score = 85.3%
```

## 9. Teacher-Friendly Explanation

The confusion matrix shows how many predictions are correct and incorrect for normal and suspicious classes. Accuracy tells the total correct predictions. Precision tells how reliable the suspicious alerts are. Recall tells how many real suspicious cases were detected. F1-score balances precision and recall. In this project, these metrics help evaluate whether the system correctly detects suspicious exam behavior while avoiding false alarms.

## 10. Quick Viva Answer

If the teacher asks:

```text
What is precision?
```

Answer:

```text
Precision tells how many predictions marked suspicious were actually suspicious.
```

If the teacher asks:

```text
What is recall?
```

Answer:

```text
Recall tells how many actual suspicious cases were detected by the model.
```

If the teacher asks:

```text
What is F1-score?
```

Answer:

```text
F1-score is the harmonic mean of precision and recall. It gives a balanced performance score.
```

If the teacher asks:

```text
What is confusion matrix?
```

Answer:

```text
A confusion matrix compares actual labels with predicted labels and shows true positives, true negatives, false positives, and false negatives.
```
