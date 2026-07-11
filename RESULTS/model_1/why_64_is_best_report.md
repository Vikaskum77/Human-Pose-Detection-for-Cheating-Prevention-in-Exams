# Model 1 Comparison Report: Bi-LSTM 64 vs 128

## Final Recommendation

Use the **64-unit Bi-LSTM** as the main project/app model for now.

The 128-unit model is not wrong, but it is not better for the current project goal. It catches more suspicious cases, but it also creates more false alarms and uses more parameters.

## Main Comparison Table

| Metric | 64 Units Current Model | 128 Units Model 1 | Better |
|---|---:|---:|---|
| Parameters | 162,369 | 390,209 | 64 units |
| Model size | 1.90 MB | 4.51 MB | 64 units |
| Best threshold | 0.45 | 0.56 | Depends |
| Test accuracy | 97.07% | 96.81% | 64 units |
| Test precision | 98.36% | 95.83% | 64 units |
| Test recall | 95.74% | 97.87% | 128 units |
| Test F1-score | 97.04% | 96.84% | 64 units |
| False alarms | 3 | 8 | 64 units |
| Missed suspicious | 8 | 4 | 128 units |

## Confusion Matrix Comparison

64-unit model:

```text
[[185, 3],
 [8, 180]]
```

128-unit model:

```text
[[180, 8],
 [4, 184]]
```

Matrix format:

```text
[[True Normal, False Alarm],
 [Missed Suspicious, True Suspicious]]
```

## Why 64 Units Is Best Here

1. **Higher accuracy:** 64 units gives 97.07%, while 128 units gives 96.81%.
2. **Higher precision:** 64 units gives 98.36%, while 128 units gives 95.83%. This means the 64-unit model makes fewer false suspicious predictions.
3. **Fewer false alarms:** 64 units has only 3 false alarms, while 128 units has 8.
4. **Better F1-score:** 64 units gives 97.04%, while 128 units gives 96.84%.
5. **Smaller model:** 64 units has 162,369 parameters, while 128 units has 390,209. The 128-unit model has about 2.40x more parameters.
6. **Better for real exam monitoring:** In an exam system, false alarms are serious because they can wrongly mark a normal student as suspicious.

## Advantage and Disadvantage

| Model | Advantages | Disadvantages |
|---|---|---|
| 64 units | Higher accuracy, higher precision, higher F1-score, fewer false alarms, smaller and faster. | Misses more suspicious sequences than 128 units: 8 vs 4. |
| 128 units | Higher recall, detects more suspicious sequences, fewer missed suspicious cases. | More false alarms, lower precision, larger model, slower training/inference, not necessary for the current dataset size. |

## Simple Teacher/Viva Answer

The 64-unit Bi-LSTM is best for my current project because it gives the best balanced performance. It has slightly higher accuracy and F1-score, much better precision, fewer false alarms, and a smaller model size. The 128-unit model improves recall and reduces missed suspicious cases, but it increases false alarms from 3 to 8. Therefore, for a fair exam monitoring system, the 64-unit model is better unless the main priority is only to catch maximum suspicious behavior.

## Generated Graphs

- `metric_comparison_graph.png`
- `error_comparison_graph.png`
- `resource_comparison_graph.png`
- `model_selection_dashboard.png`

## Generated Tables

- `model_comparison_table.csv`
- `advantages_disadvantages.csv`
