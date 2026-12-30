from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "understandable_video_pipeline.pdf"

NAVY = "#17324D"
BLUE = "#2F6F9F"
TEAL = "#2A8C82"
GOLD = "#D99A22"
RED = "#B84A4A"
INK = "#263238"
GREY = "#5F6B73"
LIGHT_BLUE = "#EAF3F8"
LIGHT_TEAL = "#E8F5F2"
LIGHT_GOLD = "#FFF5DD"
LIGHT_RED = "#FBECEC"
LIGHT_GREY = "#F3F5F6"
WHITE = "#FFFFFF"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def setup_page(title: str, subtitle: str, page_no: int):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=WHITE)
    fig.text(0.07, 0.945, title, fontsize=22, fontweight="bold", color=NAVY)
    fig.text(0.07, 0.915, subtitle, fontsize=10.5, color=GREY)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.895, 0.895], color="#D5DEE5", linewidth=1.2))
    fig.text(0.07, 0.035, "Human-readable explanation of the implemented project pipeline", fontsize=8.5, color=GREY)
    fig.text(0.93, 0.035, f"{page_no}", fontsize=8.5, color=GREY, ha="right")
    return fig


def rounded_box(fig, x, y, w, h, title, body, color=LIGHT_BLUE, edge=BLUE, title_color=NAVY, body_size=10.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        transform=fig.transFigure,
        linewidth=1.5,
        edgecolor=edge,
        facecolor=color,
    )
    fig.add_artist(patch)
    fig.text(x + 0.018, y + h - 0.032, title, fontsize=11.5, fontweight="bold", color=title_color, va="top")
    wrapped = "\n".join(textwrap.wrap(body, width=max(24, int(w * 145))))
    fig.text(x + 0.018, y + h - 0.072, wrapped, fontsize=body_size, color=INK, va="top", linespacing=1.35)


def text_block(fig, x, y, w, text, size=11, color=INK, line_spacing=1.35, weight="normal", align="left"):
    wrapped = "\n".join(textwrap.wrap(text, width=max(30, int(w * 145))))
    fig.text(x, y, wrapped, fontsize=size, color=color, va="top", ha=align, linespacing=line_spacing, fontweight=weight)


def arrow(fig, x1, y1, x2, y2, color=BLUE, width=1.8):
    fig.add_artist(FancyArrowPatch((x1, y1), (x2, y2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=13, linewidth=width, color=color))


def page1(pdf: PdfPages):
    fig = setup_page("From Video Dataset to Final Prediction", "A simple picture of what happens from the first recorded video to the final result", 1)
    text_block(fig, 0.07, 0.865, 0.86, "The system does not judge a student from one image. It first turns each video into a time-ordered set of measurements, then studies groups of measurements to learn normal and suspicious behaviour.", size=12)

    boxes = [
        (0.10, 0.68, 0.22, 0.10, "1. Collect videos", "Normal and suspicious examples"),
        (0.39, 0.68, 0.22, 0.10, "2. Select frames", "Keep every third raw frame"),
        (0.68, 0.68, 0.22, 0.10, "3. Measure behaviour", "MediaPipe + YOLOv8"),
        (0.10, 0.49, 0.22, 0.10, "4. Make frame rows", "244 numbers for each selected frame"),
        (0.39, 0.49, 0.22, 0.10, "5. Make windows", "30 rows; move 15 rows each time"),
        (0.68, 0.49, 0.22, 0.10, "6. Decide", "Bi-LSTM + threshold + evidence"),
    ]
    for x, y, w, h, title, body in boxes:
        rounded_box(fig, x, y, w, h, title, body, LIGHT_BLUE, BLUE, body_size=9.2)
    arrow(fig, 0.32, 0.73, 0.385, 0.73)
    arrow(fig, 0.61, 0.73, 0.675, 0.73)
    arrow(fig, 0.79, 0.68, 0.79, 0.60)
    arrow(fig, 0.68, 0.54, 0.615, 0.54)
    arrow(fig, 0.39, 0.54, 0.325, 0.54)
    text_block(fig, 0.10, 0.405, 0.80, "Project totals after preparation", size=13, color=NAVY, weight="bold")
    rounded_box(fig, 0.10, 0.27, 0.23, 0.09, "102 videos", "51 normal + 51 suspicious", LIGHT_TEAL, TEAL, body_size=9.2)
    rounded_box(fig, 0.385, 0.27, 0.23, 0.09, "31,555 rows", "One row per processed frame", LIGHT_GOLD, GOLD, body_size=9.2)
    rounded_box(fig, 0.67, 0.27, 0.23, 0.09, "1,951 sequences", "30 sampled rows per window", LIGHT_RED, RED, body_size=9.2)
    text_block(fig, 0.10, 0.20, 0.80, "The important distinction is: a raw video frame is first converted into a feature row. Only after that are feature rows grouped into sequences for the Bi-LSTM.", size=11, color=INK)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page2(pdf: PdfPages):
    fig = setup_page("Step 1: Collect and Label the Videos", "The label belongs to the whole recorded video", 2)
    rounded_box(fig, 0.08, 0.68, 0.37, 0.16, "Normal videos", "Writing normally, natural head movement, normal hand movement, face visible, no prohibited object.", LIGHT_TEAL, TEAL)
    rounded_box(fig, 0.55, 0.68, 0.37, 0.16, "Suspicious videos", "Phone, book or chit, repeated side-looking, continuous looking down, face hidden, repeated hand-near-face movement, or extra person.", LIGHT_RED, RED)
    arrow(fig, 0.275, 0.68, 0.275, 0.60, TEAL)
    arrow(fig, 0.735, 0.68, 0.735, 0.60, RED)
    rounded_box(fig, 0.20, 0.42, 0.60, 0.15, "Folder label", "A video in the normal folder receives label 0. A video in the suspicious folder receives label 1. Every selected frame and sequence from that video keeps the same label.", LIGHT_BLUE, BLUE)
    text_block(fig, 0.08, 0.34, 0.84, "Why label the video first?", size=13, color=NAVY, weight="bold")
    text_block(fig, 0.08, 0.29, 0.84, "The system is learning from examples. It needs to know which recorded examples show normal behaviour and which recorded examples show suspicious behaviour. The label is not guessed from one frame; it is inherited from the video category.", size=11)
    rounded_box(fig, 0.08, 0.12, 0.84, 0.10, "Good recording practice", "Use a similar camera position, include different people and lighting, record suspicious behaviours separately at first, and obtain permission from recorded participants.", LIGHT_GOLD, GOLD, body_size=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page3(pdf: PdfPages):
    fig = setup_page("Step 2: What Does Frame Stride 3 Mean?", "Stride 3 controls which raw video frames are analysed", 3)
    text_block(fig, 0.08, 0.855, 0.84, "The video still contains all of its original frames. The system reads them in order, but it analyses only every third frame. Stride 3 is about raw frame counting, not seconds.", size=11.2)

    x0, dx, y = 0.10, 0.095, 0.69
    for i in range(1, 13):
        x = x0 + (i - 1) * dx
        selected = i % 3 == 0
        color = TEAL if selected else LIGHT_GREY
        edge = TEAL if selected else "#B8C1C7"
        fig.add_artist(Rectangle((x, y), 0.065, 0.075, transform=fig.transFigure, facecolor=color, edgecolor=edge, linewidth=1.2))
        fig.text(x + 0.0325, y + 0.044, str(i), fontsize=9.5, ha="center", va="center", color=WHITE if selected else GREY, fontweight="bold")
        fig.text(x + 0.0325, y - 0.025, "use" if selected else "skip", fontsize=8.5, ha="center", color=TEAL if selected else GREY)
    fig.text(0.10, 0.80, "Raw frame number", fontsize=10.5, color=NAVY, fontweight="bold")
    fig.text(0.10, 0.605, "Selected frames: 3, 6, 9, 12, ...", fontsize=11, color=TEAL, fontweight="bold")

    rounded_box(fig, 0.08, 0.40, 0.39, 0.13, "Why use stride 3?", "Neighbouring frames are often almost identical. Keeping every third frame reduces repeated information and makes feature extraction faster while preserving useful movement.", LIGHT_TEAL, TEAL, body_size=9.8)
    rounded_box(fig, 0.53, 0.40, 0.39, 0.13, "What stride 3 does not mean", "It does not mean 3 seconds, 3 milliseconds, or exactly three saved images. It means one analysed frame after every three raw frame positions.", LIGHT_GOLD, GOLD, body_size=9.8)
    text_block(fig, 0.08, 0.33, 0.84, "The real-time gap depends on FPS", size=13, color=NAVY, weight="bold")
    rounded_box(fig, 0.08, 0.18, 0.25, 0.09, "30 FPS", "3 / 30 = 0.10 s", LIGHT_BLUE, BLUE, body_size=9.5)
    rounded_box(fig, 0.375, 0.18, 0.25, 0.09, "15 FPS", "3 / 15 = 0.20 s", LIGHT_BLUE, BLUE, body_size=9.5)
    rounded_box(fig, 0.67, 0.18, 0.25, 0.09, "60 FPS", "3 / 60 = 0.05 s", LIGHT_BLUE, BLUE, body_size=9.5)
    text_block(fig, 0.08, 0.115, 0.84, "At 30 FPS, each selected frame is about 100 milliseconds after the previous selected frame. The project therefore samples time approximately every 0.1 seconds, but the exact value changes with the source FPS.", size=10.5)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page4(pdf: PdfPages):
    fig = setup_page("Step 3: How One Selected Frame Becomes Features", "One selected frame produces one row of 244 numerical features", 4)
    rounded_box(fig, 0.08, 0.72, 0.84, 0.10, "One selected frame", "For example: raw frame 30 from normal_01.mp4 at 1.0 seconds.", LIGHT_GOLD, GOLD)
    arrow(fig, 0.50, 0.72, 0.28, 0.62, BLUE)
    arrow(fig, 0.50, 0.72, 0.72, 0.62, BLUE)
    rounded_box(fig, 0.08, 0.42, 0.39, 0.18, "MediaPipe branch", "Measures the person: 33 pose landmarks, body position, movement, head direction, face visibility, hand near face, and body leaning. Total: 239 values.", LIGHT_BLUE, BLUE, body_size=9.7)
    rounded_box(fig, 0.53, 0.42, 0.39, 0.18, "YOLOv8 branch", "Looks for objects and people: phone, book, chit, and person. The detections become project flags such as phone detected and extra person detected. Total: 5 flag values.", LIGHT_TEAL, TEAL, body_size=9.7)
    arrow(fig, 0.275, 0.42, 0.275, 0.33, BLUE)
    arrow(fig, 0.725, 0.42, 0.725, 0.33, BLUE)
    rounded_box(fig, 0.18, 0.18, 0.64, 0.12, "One frame feature row", "239 MediaPipe values + 5 YOLO/project values = 244 features, stored with video name, frame number, timestamp, reason, and label.", LIGHT_RED, RED, body_size=10)
    text_block(fig, 0.08, 0.12, 0.84, "Important: the system does not pass a raw image directly into the Bi-LSTM. It first converts each selected frame into this numerical row. The Bi-LSTM later receives groups of rows.", size=10.5, color=INK)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page5(pdf: PdfPages):
    fig = setup_page("Step 4: What Does Sequence Length 30 Mean?", "Thirty means 30 sampled feature rows, not 30 seconds", 5)
    text_block(fig, 0.08, 0.855, 0.84, "After frame extraction, the project has a time-ordered list of 244-feature rows. The Bi-LSTM reads 30 of these rows together so it can see a short behaviour pattern.", size=11)

    x0, dx, y = 0.10, 0.026, 0.67
    for i in range(30):
        x = x0 + i * dx
        fig.add_artist(Rectangle((x, y), 0.020, 0.055, transform=fig.transFigure, facecolor=BLUE if i in (0, 29) else LIGHT_BLUE, edgecolor=BLUE, linewidth=0.5))
    fig.text(0.10, 0.745, "30 sampled feature rows", fontsize=11, color=NAVY, fontweight="bold")
    fig.text(0.10, 0.62, "row 1", fontsize=8.5, color=GREY)
    fig.text(0.83, 0.62, "row 30", fontsize=8.5, color=GREY)
    arrow(fig, 0.105, 0.59, 0.875, 0.59, TEAL, 1.5)
    fig.text(0.49, 0.565, "one temporal window", fontsize=9.5, color=TEAL, ha="center")

    rounded_box(fig, 0.08, 0.38, 0.39, 0.12, "At 30 FPS with frame stride 3", "Rows are about 0.1 seconds apart. The first and last selected rows are about 2.9 seconds apart: 29 gaps x 0.1 seconds.", LIGHT_TEAL, TEAL, body_size=9.7)
    rounded_box(fig, 0.53, 0.38, 0.39, 0.12, "Why use 30?", "It gives the model enough short-term time context to see repeated behaviour, while keeping the input size and computation manageable.", LIGHT_GOLD, GOLD, body_size=9.7)
    text_block(fig, 0.08, 0.31, 0.84, "Why not 50 or 100?", size=13, color=NAVY, weight="bold")
    text_block(fig, 0.08, 0.26, 0.84, "The model was trained with an input shape of 30 x 244. A value of 50 or 100 is possible in a new experiment, but the model must be retrained with that new input shape. It cannot be changed safely only at prediction time.", size=10.8)
    rounded_box(fig, 0.08, 0.12, 0.84, 0.08, "Model input", "30 time positions x 244 features = 7,320 numerical values for one prediction window.", LIGHT_BLUE, BLUE, body_size=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page6(pdf: PdfPages):
    fig = setup_page("Step 5: What Does Sequence Stride 15 Mean?", "Fifteen is the jump to the next window, not 15 seconds", 6)
    text_block(fig, 0.08, 0.855, 0.84, "Sequence stride tells the system where the next 30-row window begins. It is measured in already-processed feature rows.", size=11.2)

    x0, dx, y = 0.08, 0.0178, 0.68
    for i in range(45):
        x = x0 + i * dx
        if i < 30:
            face, edge = LIGHT_BLUE, BLUE
        else:
            face, edge = LIGHT_GREY, "#B8C1C7"
        fig.add_artist(Rectangle((x, y), 0.0145, 0.055, transform=fig.transFigure, facecolor=face, edgecolor=edge, linewidth=0.4))
    for i in range(15, 45):
        x = x0 + i * dx
        fig.add_artist(Rectangle((x, y - 0.085), 0.0145, 0.055, transform=fig.transFigure, facecolor=LIGHT_TEAL, edgecolor=TEAL, linewidth=0.4))
    fig.text(0.08, 0.755, "Sequence 1: rows 1-30", fontsize=10, color=BLUE, fontweight="bold")
    fig.text(0.08, 0.585, "Sequence 2: rows 16-45", fontsize=10, color=TEAL, fontweight="bold")
    fig.text(0.48, 0.615, "shared rows 16-30\n= 15-row overlap", fontsize=9.5, color=RED, ha="center", va="center")
    arrow(fig, 0.08, 0.53, 0.34, 0.53, BLUE)
    fig.text(0.21, 0.505, "next window starts 15 rows later", fontsize=9.2, color=BLUE, ha="center")

    rounded_box(fig, 0.08, 0.31, 0.39, 0.12, "At 30 FPS and frame stride 3", "15 sampled rows x 0.1 seconds = a 1.5-second shift between window starts.", LIGHT_TEAL, TEAL, body_size=9.8)
    rounded_box(fig, 0.53, 0.31, 0.39, 0.12, "Why use stride 15?", "It gives 50 percent overlap. A behaviour near the end of one window also appears in the next window, so short events are less likely to be missed.", LIGHT_GOLD, GOLD, body_size=9.8)
    text_block(fig, 0.08, 0.24, 0.84, "What it does not mean", size=13, color=NAVY, weight="bold")
    text_block(fig, 0.08, 0.19, 0.84, "Stride 15 is not 15 seconds, not 15 raw frames, and not a new video. It means move forward by 15 processed feature rows while keeping the window length at 30 rows.", size=10.8)
    rounded_box(fig, 0.08, 0.09, 0.84, 0.06, "Simple interpretation", "30 = how much behaviour the model sees at once. 15 = how far the next observation window moves.", LIGHT_RED, RED, body_size=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page7(pdf: PdfPages):
    fig = setup_page("Putting the Three Numbers Together", "Frame stride 3, sequence length 30, and sequence stride 15", 7)
    text_block(fig, 0.08, 0.855, 0.84, "These three settings operate at different levels. Confusing them is the main reason the timing of the project seems unclear.", size=11.2)
    rounded_box(fig, 0.08, 0.64, 0.25, 0.15, "Frame stride = 3", "Chooses every third raw video frame. At 30 FPS: one selected frame every 0.1 seconds.", LIGHT_BLUE, BLUE, body_size=9.7)
    rounded_box(fig, 0.375, 0.64, 0.25, 0.15, "Sequence length = 30", "Collects 30 selected feature rows for one Bi-LSTM input. At 30 FPS: about 2.9 seconds from first to last row.", LIGHT_TEAL, TEAL, body_size=9.7)
    rounded_box(fig, 0.67, 0.64, 0.25, 0.15, "Sequence stride = 15", "Starts the next 30-row window 15 selected rows later. At 30 FPS: the next window starts about 1.5 seconds later.", LIGHT_GOLD, GOLD, body_size=9.7)

    text_block(fig, 0.08, 0.54, 0.84, "One complete example at 30 FPS", size=13, color=NAVY, weight="bold")
    rows = [
        ("Raw video frames", "3, 6, 9, 12, ..., 90, 93, ..., 135"),
        ("Processed rows", "1, 2, 3, 4, ..., 30, 31, ..., 45"),
        ("Window 1", "rows 1-30 -> raw frames 3-90 -> about 0.1-3.0 seconds"),
        ("Window 2", "rows 16-45 -> raw frames 48-135 -> about 1.6-4.5 seconds"),
        ("Overlap", "rows 16-30 are shared -> 15 rows -> about 1.5 seconds of shared time"),
    ]
    y = 0.47
    for label, value in rows:
        fig.add_artist(Rectangle((0.08, y - 0.032), 0.22, 0.045, transform=fig.transFigure, facecolor=NAVY, edgecolor=NAVY))
        fig.text(0.09, y - 0.009, label, fontsize=9.3, color=WHITE, va="center", fontweight="bold")
        fig.add_artist(Rectangle((0.30, y - 0.032), 0.62, 0.045, transform=fig.transFigure, facecolor=LIGHT_GREY if y != 0.47 else LIGHT_BLUE, edgecolor="#D5DEE5"))
        fig.text(0.315, y - 0.009, value, fontsize=9.2, color=INK, va="center")
        y -= 0.065
    rounded_box(fig, 0.08, 0.08, 0.84, 0.09, "The key idea", "Frame stride decides which frames become rows. Sequence length decides how many rows the model sees. Sequence stride decides how far the next window moves.", LIGHT_RED, RED, body_size=10.2)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page8(pdf: PdfPages):
    fig = setup_page("Step 6: From Sequences to the Final Prediction", "The Bi-LSTM learns time patterns, then the system explains the result", 8)
    rounded_box(fig, 0.08, 0.73, 0.22, 0.11, "30 x 244", "One sequence", LIGHT_BLUE, BLUE, body_size=9.5)
    rounded_box(fig, 0.39, 0.73, 0.22, 0.11, "Bi-LSTM", "Learns repeated behaviour", LIGHT_TEAL, TEAL, body_size=9.5)
    rounded_box(fig, 0.70, 0.73, 0.22, 0.11, "Sigmoid score", "A value from 0 to 1", LIGHT_GOLD, GOLD, body_size=9.5)
    arrow(fig, 0.30, 0.785, 0.385, 0.785)
    arrow(fig, 0.61, 0.785, 0.695, 0.785)
    rounded_box(fig, 0.16, 0.51, 0.68, 0.11, "Bi-LSTM architecture", "64 forward units + 64 backward units -> dropout -> 32-unit dense layer -> sigmoid output", LIGHT_GREY, BLUE, body_size=10.2)
    text_block(fig, 0.08, 0.43, 0.84, "Threshold", size=13, color=NAVY, weight="bold")
    rounded_box(fig, 0.08, 0.31, 0.39, 0.09, "Score below 0.45", "Normal model prediction", LIGHT_TEAL, TEAL, body_size=9.8)
    rounded_box(fig, 0.53, 0.31, 0.39, 0.09, "Score 0.45 or higher", "Suspicious model prediction", LIGHT_RED, RED, body_size=9.8)
    text_block(fig, 0.08, 0.25, 0.84, "Evidence rules", size=13, color=NAVY, weight="bold")
    text_block(fig, 0.08, 0.21, 0.84, "The system also checks repeated or strong evidence such as a phone hit, at least three object detections, repeated extra-person evidence, long face-missing periods, continuous looking down, repeated hand-near-face behaviour, repeated side-looking, or repeated body leaning.", size=10.2)
    rounded_box(fig, 0.08, 0.08, 0.84, 0.08, "Final result", "Normal or suspicious, with the suspicious sequence, reason, start time, end time, and logs. An alert is evidence for review, not automatic proof.", LIGHT_GOLD, GOLD, body_size=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page9(pdf: PdfPages):
    fig = setup_page("Plain-Language Summary", "The complete process in one explanation", 9)
    text = (
        "The project begins with recorded videos of normal and suspicious examination behaviour. "
        "The videos are stored in separate categories, so each video already has a label. OpenCV reads each video in order. "
        "For the reported model, every third raw frame is selected. This is frame stride 3. At 30 frames per second, the selected frames are about 100 milliseconds apart. "
        "Each selected frame is analysed by MediaPipe and YOLOv8. MediaPipe measures the person and movement; YOLOv8 looks for objects and additional people. "
        "Together they create 244 numerical features for that selected frame. The row also stores the video name, frame number, timestamp, reason, and label, so the evidence can always be traced back to the original video. "
        "After all frames have become rows, the rows are grouped by video and placed in time order. Thirty rows form one sequence. This is sequence length 30. The next sequence starts 15 rows later. This is sequence stride 15, so consecutive windows overlap by 15 rows. "
        "At 30 FPS with frame stride 3, one 30-row sequence covers about 2.9 seconds from its first to its last selected row, and the next window begins about 1.5 seconds later. "
        "The Bi-LSTM studies each 30 by 244 sequence and produces a suspicious probability. The trained threshold is 0.45. The system also checks repeated object and behaviour evidence. Finally, it reports a normal or suspicious result with reasons and timestamps."
    )
    rounded_box(fig, 0.08, 0.60, 0.84, 0.24, "Complete explanation", text, LIGHT_BLUE, BLUE, body_size=11)
    text_block(fig, 0.08, 0.49, 0.84, "Short answer", size=13, color=NAVY, weight="bold")
    short = (
        "Frame stride 3 decides which raw frames are analysed. Sequence length 30 decides how many processed feature rows the Bi-LSTM sees at one time. Sequence stride 15 decides how far the next overlapping window moves. One selected frame becomes one 244-feature row; 30 such rows become one model input; the Bi-LSTM and evidence rules then produce the final result."
    )
    rounded_box(fig, 0.08, 0.27, 0.84, 0.15, "In one sentence", short, LIGHT_TEAL, TEAL, body_size=11)
    text_block(fig, 0.08, 0.17, 0.84, "This explanation intentionally describes the behaviour of the system in plain language rather than showing implementation code.", size=10.5, color=GREY)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUTPUT) as pdf:
        page1(pdf)
        page2(pdf)
        page3(pdf)
        page4(pdf)
        page5(pdf)
        page6(pdf)
        page7(pdf)
        page8(pdf)
        page9(pdf)
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
