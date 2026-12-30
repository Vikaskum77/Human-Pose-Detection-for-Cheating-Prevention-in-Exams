from __future__ import annotations

from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "flow_diagrams_black_white"
W, H = 1800, 900
BLACK = "#000000"
WHITE = "#FFFFFF"


def get_font(size: int, bold: bool = False):
    names = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for name in names:
        path = Path(name)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


TITLE = get_font(38, True)
SUBTITLE = get_font(22)
BOX_TITLE = get_font(24, True)
BODY = get_font(21)
SMALL = get_font(18)


def new_page(title: str, subtitle: str):
    image = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 42), title, fill=BLACK, font=TITLE)
    draw.text((62, 98), subtitle, fill=BLACK, font=SUBTITLE)
    draw.line((60, 145, W - 60, 145), fill=BLACK, width=2)
    return image, draw


def wrap(lines: list[str], width: int = 26) -> list[str]:
    result: list[str] = []
    for line in lines:
        result.extend(textwrap.wrap(line, width=width) or [""])
    return result


def box(draw, xy, title: str, lines: list[str], width: int = 26):
    x1, y1, x2, y2 = xy
    draw.rectangle(xy, outline=BLACK, fill=WHITE, width=3)
    draw.text((x1 + 18, y1 + 18), title, fill=BLACK, font=BOX_TITLE)
    y = y1 + 60
    for line in wrap(lines, width):
        draw.text((x1 + 18, y), line, fill=BLACK, font=BODY)
        y += 31


def arrow(draw, start, end):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=BLACK, width=4)
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 >= x1 else -1
        points = [(x2, y2), (x2 - direction * 18, y2 - 10), (x2 - direction * 18, y2 + 10)]
    else:
        direction = 1 if y2 >= y1 else -1
        points = [(x2, y2), (x2 - 10, y2 - direction * 18), (x2 + 10, y2 - direction * 18)]
    draw.polygon(points, fill=BLACK)


def footer(draw, text: str):
    draw.text((62, H - 48), text, fill=BLACK, font=SMALL)


def mediapipe():
    image, draw = new_page(
        "MediaPipe Feature Extraction",
        "The same selected frame is analysed by three MediaPipe tools.",
    )
    box(draw, (70, 300, 350, 520), "Frame", ["One selected", "video frame"])
    box(draw, (480, 230, 820, 570), "Pose", ["33 body points", "132 pose values", "99 motion values"])
    box(draw, (930, 230, 1270, 570), "Face", ["Face present/missing", "Head left/right", "Head up/down"])
    box(draw, (1380, 230, 1730, 570), "Hands", ["Hand landmarks", "Hand near face"])
    arrow(draw, (350, 410), (480, 410))
    arrow(draw, (820, 570), (820, 680))
    arrow(draw, (1100, 570), (1100, 680))
    arrow(draw, (1550, 570), (1550, 680))
    box(draw, (530, 690, 1270, 820), "Frame features", ["MediaPipe outputs", "are combined with YOLO."])
    footer(draw, "Pose motion is calculated using the previous frame from the same video.")
    image.save(OUT / "mediapipe_simple_bw.png")


def yolo():
    image, draw = new_page(
        "YOLOv8 Object Detection",
        "YOLO receives one selected frame and detects objects.",
    )
    box(draw, (70, 320, 360, 530), "Frame", ["Image sent", "to YOLO"])
    box(draw, (500, 260, 850, 590), "YOLOv8", ["Phone", "Book", "Chit", "Person", "Box + confidence"])
    box(draw, (990, 260, 1350, 590), "Filter", ["Check confidence", "Remove weak detections"])
    box(draw, (1490, 260, 1740, 590), "Flags", ["Phone: 0/1", "Book: 0/1", "Chit: 0/1", "Person: 0/1"])
    arrow(draw, (360, 425), (500, 425))
    arrow(draw, (850, 425), (990, 425))
    arrow(draw, (1350, 425), (1490, 425))
    box(draw, (480, 690, 1320, 820), "Example", ["Phone detected", "phone_detected = 1"])
    footer(draw, "The custom YOLO model classes are phone, book, chit, and person.")
    image.save(OUT / "yolov8_simple_bw.png")


def bilstm():
    image, draw = new_page(
        "Bi-LSTM Classifier",
        "The model receives 30 processed frames with 244 features each.",
    )
    boxes = [
        ((50, 330, 320, 570), "Input", ["30 x 244", "7,320 values"]),
        ((390, 330, 690, 570), "Bi-LSTM", ["64 forward", "64 backward"]),
        ((760, 330, 1010, 570), "Dropout", ["Rate 0.30"]),
        ((1080, 330, 1340, 570), "Dense", ["32 ReLU units"]),
        ((1410, 330, 1680, 570), "Output", ["Sigmoid", "Suspicious score"]),
    ]
    for coords, title, lines in boxes:
        box(draw, coords, title, lines)
    for first, second in zip(boxes[:-1], boxes[1:]):
        arrow(draw, (first[0][2], 450), (second[0][0], 450))
    box(draw, (500, 690, 1320, 820), "Decision", ["Score >= 0.45: suspicious", "Score < 0.45: normal"])
    footer(draw, "The YOLO and MediaPipe features are included before the Bi-LSTM input.")
    image.save(OUT / "bilstm_simple_bw.png")


def overall():
    image, draw = new_page(
        "Overall Project Workflow",
        "Simple flow of the implemented examination monitoring system.",
    )
    top = [
        ((50, 250, 270, 450), "1. Input", ["Video", "or webcam"]),
        ((330, 250, 550, 450), "2. OpenCV", ["Read frames", "Every 3rd frame"]),
        ((610, 250, 830, 450), "3. Features", ["MediaPipe", "YOLOv8"]),
        ((890, 250, 1110, 450), "4. Fusion", ["244 features", "per frame"]),
        ((1170, 250, 1390, 450), "5. Windows", ["30 rows", "stride 15"]),
        ((1450, 250, 1730, 450), "6. Bi-LSTM", ["Learn time", "patterns"]),
    ]
    for coords, title, lines in top:
        box(draw, coords, title, lines)
    for first, second in zip(top[:-1], top[1:]):
        arrow(draw, (first[0][2], 350), (second[0][0], 350))
    box(draw, (600, 620, 950, 800), "7. Decision", ["Threshold", "and rules"])
    box(draw, (1050, 620, 1400, 800), "8. Result", ["Normal or", "suspicious"])
    arrow(draw, (1590, 450), (1590, 550))
    arrow(draw, (1590, 550), (775, 550))
    arrow(draw, (775, 550), (775, 620))
    arrow(draw, (950, 710), (1050, 710))
    footer(draw, "Alert is for human review; it is not proof of cheating.")
    image.save(OUT / "overall_workflow_simple_bw.png")


def overall_complete():
    width, height = 2100, 2350
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 38), "Complete Project Workflow", fill=BLACK, font=TITLE)
    draw.text((62, 95), "How a video becomes tracked feature sequences and a final decision", fill=BLACK, font=SUBTITLE)
    draw.line((60, 140, width - 60, 140), fill=BLACK, width=2)

    def b(xy, title, lines, wrap_width=27):
        box(draw, xy, title, lines, wrap_width)

    # Input and frame selection.
    b((650, 180, 1450, 310), "1. Video input", ["Dataset video, uploaded video, or webcam"], 55)
    arrow(draw, (1050, 310), (1050, 350))
    b((650, 360, 1450, 550), "2. OpenCV frame sampling", [
        "Read the video and keep every third raw frame (stride = 3)",
        "The selected frame is a BGR NumPy image sent to both branches",
        "Timestamp is frame_no / FPS; sampling is not a universal millisecond interval",
    ], 62)

    # Parallel branches.
    arrow(draw, (820, 550), (515, 600))
    arrow(draw, (1280, 550), (1585, 600))
    b((70, 600, 960, 980), "3A. MediaPipe feature extraction", [
        "Convert BGR frame to RGB",
        "Pose: 33 landmarks x 4 = 132 values",
        "Pose motion: 33 landmarks x 3 = 99 values",
        "Face/head: 5 flags",
        "Hands: 1 flag",
        "Body lean: 2 flags",
        "MediaPipe total = 239 values",
    ], 48)
    b((1140, 600, 2030, 980), "3B. YOLOv8 object detection", [
        "Input: same BGR frame image",
        "Internal resize, colour conversion, normalisation, tensor",
        "Detect phone, book, chit, person",
        "Apply confidence filters",
        "Convert detections to project flags: phone, book, chit, laptop schema flag, extra person",
        "YOLO total = 5 values",
    ], 48)

    # Merge.
    arrow(draw, (515, 980), (515, 1030))
    arrow(draw, (1585, 980), (1585, 1030))
    b((300, 1040, 1800, 1210), "4. Frame-level feature fusion and tracking", [
        "239 MediaPipe values + 5 YOLO values = 244 features per processed frame",
        "Track the row with video_name, frame_no, timestamp_sec, primary_reason, and label",
    ], 86)
    arrow(draw, (1050, 1210), (1050, 1250))

    # Sequence construction and classifier.
    b((300, 1270, 1800, 1510), "5. Sequence builder", [
        "Group by video_name; sort by frame_no so rows never mix between videos",
        "Window = 30 rows; stride = 15 means the next window starts 15 rows later",
        "30 rows are not 30 seconds; at 30 FPS and raw stride 3, first-to-last is about 2.9 seconds",
        "Totals: 31,555 processed rows -> 1,951 sequences",
    ], 86)
    arrow(draw, (1050, 1510), (1050, 1550))
    b((300, 1570, 1800, 1750), "6. Bi-LSTM input and model", [
        "Input = 30 x 244 = 7,320 values",
        "Bi-LSTM: 64 forward + 64 backward -> Dropout -> Dense 32 ReLU -> Sigmoid score",
    ], 90)
    arrow(draw, (1050, 1750), (1050, 1790))
    b((300, 1810, 1800, 1970), "7. Final decision", [
        "Threshold 0.45 plus rules: phone hit, 3 object hits, 2 suspicious sequences, or 20% behavioural ratio",
        "The numerical score is converted into normal or suspicious",
    ], 90)
    arrow(draw, (1050, 1970), (1050, 2010))
    b((550, 2030, 1550, 2190), "Output", [
        "Normal/suspicious result with reasons, timestamps, and logs",
        "Human review follows; an alert is not proof of misconduct",
    ], 75)
    draw.text((70, 2280), "One selected frame -> MediaPipe + YOLOv8 -> 244-feature row -> tracked 30-row window -> Bi-LSTM decision", fill=BLACK, font=SMALL)
    image.save(OUT / "overall_complete_bw.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mediapipe()
    yolo()
    bilstm()
    overall()
    overall_complete()
    for path in sorted(OUT.glob("*.png")):
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
