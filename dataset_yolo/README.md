# Exam Object YOLO Dataset

Use this folder for fine-tuning YOLO on exam-specific objects.

Expected layout:

```text
dataset_yolo/
  exam_objects.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

Use exam-like images only. Avoid broad public image datasets unless you manually review them first, because generic `person` or `book` datasets can contain irrelevant scenes.

Curated Wikimedia review images, if downloaded, are stored here:

```text
dataset_yolo/images/unlabeled_exam_like/
```

These files are for review and annotation only. They are not used by YOLO training until you move annotated images into `images/train` and `images/val` with matching labels.

For every image, create a matching `.txt` label file with YOLO boxes:

```text
class_id x_center y_center width height
```

Coordinates must be normalized from `0.0` to `1.0`.

Classes:

```text
0 phone
1 book
2 chit
3 person
```

You can export frames from the current video dataset for annotation:

```powershell
.\.venv\Scripts\python.exe scripts\export_yolo_frames.py --every-seconds 1 --max-per-video 30
```

After annotation, train with:

```powershell
.\.venv\Scripts\python.exe scripts\train_yolo_objects.py --data dataset_yolo/exam_objects.yaml
```

The script copies the best weights to:

```text
models/exam_objects_yolov8.pt
```

The app automatically uses that file when it exists. Until then, it falls back to `yolov8n.pt`.
