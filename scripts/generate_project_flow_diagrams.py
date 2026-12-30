from __future__ import annotations

from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "flow_diagrams"

WIDTH = 2000
HEIGHT = 1200
BG = "#F7FAFC"
INK = "#102A43"
MUTED = "#486581"
BLUE = "#D9EAF7"
TEAL = "#D8F3EC"
PURPLE = "#E8DDF8"
ORANGE = "#FCE8CF"
GREEN = "#DFF3D8"
RED = "#FBE0E0"
WHITE = "#FFFFFF"
LINE = "#627D98"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


TITLE_FONT = font(42, True)
SUBTITLE_FONT = font(22)
BOX_TITLE_FONT = font(25, True)
BODY_FONT = font(22)
SMALL_FONT = font(19)
FOOTER_FONT = font(18)


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill=INK, font=TITLE_FONT)
    draw.text((72, 105), subtitle, fill=MUTED, font=SUBTITLE_FONT)
    draw.line((70, 150, WIDTH - 70, 150), fill="#BCCCDC", width=2)
    return image, draw


def wrapped_lines(lines: list[str], width: int = 24) -> list[str]:
    output: list[str] = []
    for line in lines:
        output.extend(textwrap.wrap(line, width=width) or [""])
    return output


def box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    fill: str,
    *,
    title_size: int | None = None,
    body_size: int | None = None,
) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=22, fill=fill, outline="#829AB1", width=3)
    title_font = font(title_size or 25, True)
    body_font = font(body_size or 22)
    draw.text((x1 + 22, y1 + 18), title, fill=INK, font=title_font)
    title_height = title_font.getbbox(title)[3] - title_font.getbbox(title)[1]
    y = y1 + 28 + title_height
    for line in wrapped_lines(lines, max(15, int((x2 - x1 - 42) / 14))):
        draw.text((x1 + 22, y), line, fill=MUTED, font=body_font)
        y += body_font.getbbox(line)[3] - body_font.getbbox(line)[1] + 9


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = LINE, width: int = 5) -> None:
    draw.line((*start, *end), fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 >= x1 else -1
        points = [
            (x2, y2),
            (x2 - direction * 18, y2 - 11),
            (x2 - direction * 18, y2 + 11),
        ]
    else:
        direction = 1 if y2 >= y1 else -1
        points = [
            (x2, y2),
            (x2 - 11, y2 - direction * 18),
            (x2 + 11, y2 - direction * 18),
        ]
    draw.polygon(points, fill=color)


def label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: str = MUTED) -> None:
    draw.text(xy, text, fill=fill, font=SMALL_FONT)


def save_mediapipe() -> None:
    image, draw = canvas(
        "MediaPipe Feature Extraction",
        "MediaPipe analyses the same selected video frame for body, face, and hand evidence.",
    )
    box(draw, (90, 220, 470, 420), "Selected frame", ["One sampled frame", "from OpenCV"], BLUE)
    label(draw, (115, 445), "Same frame is analysed by all three MediaPipe solutions.")
    arrow(draw, (470, 320), (570, 320))
    box(draw, (590, 210, 1010, 430), "MediaPipe Pose", ["33 body landmarks", "x, y, z, visibility", "132 pose values"], TEAL)
    box(draw, (1050, 210, 1470, 430), "Face Mesh", ["Face present/missing", "Head left/right", "Head up/down"], PURPLE)
    box(draw, (1510, 210, 1910, 430), "Hands", ["Hand landmarks", "Hand near face", "1 behaviour flag"], ORANGE)
    arrow(draw, (800, 430), (800, 600))
    arrow(draw, (1260, 430), (1260, 600))
    arrow(draw, (1710, 430), (1710, 600))
    box(draw, (540, 610, 1460, 840), "Frame-level MediaPipe features", [
        "Pose: 132 values",
        "Pose motion: 99 values from current vs previous pose",
        "Face/head, hand, and body-lean flags",
    ], GREEN)
    arrow(draw, (1000, 840), (1000, 970))
    box(draw, (590, 980, 1410, 1115), "Output", ["MediaPipe output is merged with YOLO into one 244-value frame row"], BLUE, body_size=20)
    label(draw, (90, 1140), "The previous pose is stored by video_name, so motion does not leak between videos.")
    image.save(OUTPUT_DIR / "mediapipe_framework.png")


def save_yolo() -> None:
    image, draw = canvas(
        "YOLOv8 Object Detection",
        "YOLOv8 receives one selected frame and converts object detections into fixed numerical flags.",
    )
    box(draw, (70, 390, 390, 650), "Selected frame", ["Image array", "from OpenCV"], BLUE)
    arrow(draw, (390, 520), (500, 520))
    box(draw, (520, 330, 900, 710), "Custom YOLOv8", [
        "Phone",
        "Book",
        "Chit",
        "Person",
        "Output: box, class, confidence",
    ], ORANGE)
    arrow(draw, (900, 520), (1010, 520))
    box(draw, (1030, 330, 1410, 710), "Confidence filtering", [
        "Phone >= 0.18",
        "Book >= 0.28",
        "Chit >= 0.25",
        "Person >= 0.60",
        "Person box area >= 5%",
    ], PURPLE, body_size=20)
    arrow(draw, (1410, 520), (1520, 520))
    box(draw, (1540, 300, 1930, 740), "Frame flags", [
        "phone_detected = 0/1",
        "book_detected = 0/1",
        "chit_detected = 0/1",
        "laptop_detected = 0/1 (if available)",
        "extra_person_detected = 0/1",
    ], GREEN, body_size=20)
    box(draw, (520, 850, 1480, 1050), "Example", [
        "YOLO detects a phone with confidence 0.87 and a bounding box.",
        "The feature row stores phone_detected = 1; raw boxes are not added to the 244-value model input.",
    ], BLUE, body_size=20)
    label(draw, (70, 1100), "The custom project model has four trained classes: phone, book, chit, and person.")
    image.save(OUTPUT_DIR / "yolov8_framework.png")


def save_bilstm() -> None:
    image, draw = canvas(
        "Bi-LSTM Classifier Architecture",
        "The classifier receives 30 processed frames, with 244 features for each frame.",
    )
    boxes = [
        ((60, 400, 380, 690), "Input tensor", ["30 x 244", "7,320 values", "30 time steps"], BLUE),
        ((440, 400, 790, 690), "Bi-LSTM", ["64 forward units", "64 backward units", "128 output values"], TEAL),
        ((850, 400, 1110, 690), "Dropout", ["Rate 0.30", "Regularisation"], PURPLE),
        ((1170, 400, 1460, 690), "Dense", ["32 units", "ReLU activation"], ORANGE),
        ((1520, 400, 1770, 690), "Dropout", ["Rate 0.20", "Regularisation"], PURPLE),
        ((1830, 400, 1980, 690), "Output", ["1 sigmoid", "P(suspicious)"], GREEN),
    ]
    for coords, title, lines, fill in boxes:
        box(draw, coords, title, lines, fill, title_size=21, body_size=18)
    for left, right in zip(boxes[:-1], boxes[1:]):
        arrow(draw, (left[0][2], 545), (right[0][0], 545))
    box(draw, (330, 820, 1670, 1020), "Decision threshold", [
        "Probability >= 0.45  ->  suspicious",
        "Probability < 0.45   ->  normal",
        "The classifier output is later combined with rule-based evidence.",
    ], RED, body_size=22)
    label(draw, (70, 1100), "YOLO and MediaPipe are feature extractors before this classifier; they are not Bi-LSTM layers.")
    image.save(OUTPUT_DIR / "bilstm_architecture.png")


def save_overall() -> None:
    image, draw = canvas(
        "Overall Human Pose Cheating Detection Workflow",
        "Simple end-to-end view of the implemented project.",
    )
    top = [
        ((70, 230, 380, 430), "1. Input", ["Uploaded video", "or webcam"], BLUE),
        ((450, 230, 760, 430), "2. OpenCV", ["Read frames", "Frame stride 3"], TEAL),
        ((830, 230, 1140, 430), "3. Detectors", ["MediaPipe", "YOLOv8"], PURPLE),
        ((1210, 230, 1520, 430), "4. Fusion", ["244 features", "per sampled frame"], ORANGE),
        ((1590, 230, 1920, 430), "5. Windows", ["30 rows", "stride 15"], GREEN),
    ]
    for coords, title, lines, fill in top:
        box(draw, coords, title, lines, fill, title_size=22, body_size=20)
    for left, right in zip(top[:-1], top[1:]):
        arrow(draw, (left[0][2], 330), (right[0][0], 330))
    bottom = [
        ((260, 650, 650, 870), "6. Bi-LSTM", ["Learn temporal", "behaviour pattern"], BLUE),
        ((800, 650, 1200, 870), "7. Decision", ["Threshold 0.45", "Object/behaviour rules"], ORANGE),
        ((1350, 650, 1740, 870), "8. Evidence", ["Reason", "timestamp", "sequence log"], TEAL),
    ]
    for coords, title, lines, fill in bottom:
        box(draw, coords, title, lines, fill, title_size=23, body_size=20)
    arrow(draw, (1755, 430), (1755, 570))
    arrow(draw, (1755, 570), (455, 570))
    arrow(draw, (455, 570), (455, 650))
    arrow(draw, (650, 760), (800, 760))
    arrow(draw, (1200, 760), (1350, 760))
    box(draw, (500, 970, 1500, 1115), "Final result", [
        "Normal or suspicious review result for human inspection",
    ], RED, body_size=21)
    arrow(draw, (1545, 760), (1500, 1040))
    label(draw, (70, 1145), "The system is decision support: an alert is not proof of academic misconduct.")
    image.save(OUTPUT_DIR / "overall_project_workflow.png")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_mediapipe()
    save_yolo()
    save_bilstm()
    save_overall()
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
