from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "outputs" / "report_assets" / "human_pose_detection_pipeline.png"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    font: ImageFont.ImageFont,
    fill: str,
    width: int,
    spacing: int = 6,
) -> None:
    x, y = xy
    for line in wrap(text, width=width):
        draw.text((x, y), line, font=font, fill=fill)
        y += font.getbbox(line)[3] - font.getbbox(line)[1] + spacing


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    body: str,
    fill: str,
    outline: str,
    title_color: str = "#111827",
    body_color: str = "#374151",
) -> None:
    title_font = load_font(25, bold=True)
    body_font = load_font(19)
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=4)
    draw.text((x1 + 24, y1 + 22), title, font=title_font, fill=title_color)
    draw_wrapped_text(draw, body, (x1 + 24, y1 + 64), body_font, body_color, width=30, spacing=4)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = "#2563EB",
) -> None:
    draw.line([start, end], fill=color, width=6)
    x1, y1 = start
    x2, y2 = end
    if x2 >= x1:
        head = [(x2, y2), (x2 - 18, y2 - 12), (x2 - 18, y2 + 12)]
    else:
        head = [(x2, y2), (x2 + 18, y2 - 12), (x2 + 18, y2 + 12)]
    draw.polygon(head, fill=color)


def draw_pose_panel(draw: ImageDraw.ImageDraw) -> None:
    panel = (70, 180, 465, 720)
    draw.rounded_rectangle(panel, radius=22, fill="#F8FAFC", outline="#334155", width=4)
    draw.text((100, 215), "Exam Video Frame", font=load_font(28, bold=True), fill="#111827")
    draw.text((100, 260), "Posture converted into landmarks", font=load_font(18), fill="#475569")

    # Desk and screen hints.
    draw.rectangle((115, 575, 420, 600), fill="#CBD5E1", outline="#64748B", width=2)
    draw.rectangle((180, 600, 205, 675), fill="#94A3B8")
    draw.rectangle((330, 600, 355, 675), fill="#94A3B8")
    draw.rounded_rectangle((120, 315, 220, 380), radius=8, fill="#E0F2FE", outline="#0284C7", width=3)
    draw.text((139, 338), "Face", font=load_font(18, bold=True), fill="#075985")

    # Pose skeleton.
    joints = {
        "head": (270, 300),
        "neck": (270, 370),
        "l_shoulder": (220, 395),
        "r_shoulder": (320, 395),
        "l_elbow": (195, 475),
        "r_elbow": (345, 470),
        "l_wrist": (170, 535),
        "r_wrist": (365, 520),
        "hip": (270, 500),
        "l_knee": (230, 610),
        "r_knee": (315, 610),
        "l_ankle": (220, 690),
        "r_ankle": (335, 690),
    }
    bones = [
        ("head", "neck"),
        ("neck", "l_shoulder"),
        ("neck", "r_shoulder"),
        ("l_shoulder", "l_elbow"),
        ("l_elbow", "l_wrist"),
        ("r_shoulder", "r_elbow"),
        ("r_elbow", "r_wrist"),
        ("neck", "hip"),
        ("hip", "l_knee"),
        ("hip", "r_knee"),
        ("l_knee", "l_ankle"),
        ("r_knee", "r_ankle"),
    ]
    for a, b in bones:
        draw.line([joints[a], joints[b]], fill="#1D4ED8", width=8)
    draw.ellipse((242, 260, 298, 316), outline="#1D4ED8", width=7, fill="#DBEAFE")
    for point in joints.values():
        x, y = point
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill="#F97316", outline="#9A3412", width=2)

    draw.rounded_rectangle((95, 750, 450, 815), radius=12, fill="#FFF7ED", outline="#F97316", width=3)
    draw.text((118, 768), "Landmarks: head, shoulders,\nelbows, wrists, hips, knees", font=load_font(20), fill="#7C2D12")


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1600, 920), "#F8FAFC")
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, 1600, 92), fill="#111827")
    draw.text(
        (45, 25),
        "Human Pose Detection in the Cheating Detection Project",
        font=load_font(38, bold=True),
        fill="#FFFFFF",
    )

    draw_pose_panel(draw)

    draw_box(
        draw,
        (565, 155, 910, 375),
        "Evidence Extractors",
        "Pose: 33 body landmarks. Face Mesh: face/head cues. Hands: hand-near-face. YOLOv8: phone, book, chit, person.",
        "#EFF6FF",
        "#2563EB",
    )
    draw_box(
        draw,
        (565, 405, 910, 625),
        "Behavior Cues",
        "Body lean, pose motion, face visibility, head direction, hand-near-face, and object evidence become exam-relevant signals.",
        "#F0FDF4",
        "#16A34A",
    )
    draw_box(
        draw,
        (565, 655, 910, 845),
        "Feature Vector",
        "Thirteen base cues plus pose landmark and motion values are combined into 244 numerical values for one frame.",
        "#FEFCE8",
        "#CA8A04",
    )
    draw_box(
        draw,
        (1030, 260, 1485, 455),
        "Temporal Understanding",
        "Thirty sampled feature rows form one sequence. The Bi-LSTM studies repeated actions instead of judging a student from one isolated frame.",
        "#FDF2F8",
        "#DB2777",
    )
    draw_box(
        draw,
        (1030, 570, 1485, 760),
        "Final Support Decision",
        "Model score and rule evidence are combined to mark behavior as normal or suspicious for human review.",
        "#F5F3FF",
        "#7C3AED",
    )

    draw_arrow(draw, (465, 450), (565, 250))
    draw_arrow(draw, (735, 375), (735, 405), "#16A34A")
    draw_arrow(draw, (735, 625), (735, 655), "#CA8A04")
    draw_arrow(draw, (910, 745), (1030, 360), "#DB2777")
    draw_arrow(draw, (1258, 455), (1258, 570), "#7C3AED")

    footer_font = load_font(20)
    draw.text(
        (70, 860),
        "Purpose: make camera-based exam monitoring more structured by converting visible posture and movement into explainable evidence.",
        font=footer_font,
        fill="#334155",
    )

    image.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
