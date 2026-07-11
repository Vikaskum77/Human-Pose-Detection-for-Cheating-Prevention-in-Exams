from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a contact sheet from image files.")
    parser.add_argument("--input", required=True, help="Folder containing images.")
    parser.add_argument("--output", required=True, help="Output contact sheet path.")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--pattern", default="*.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(Path(args.input).glob(args.pattern))[args.offset : args.offset + args.limit]
    if not files:
        raise SystemExit("No images found.")

    thumb_w, thumb_h = 160, 120
    label_h = 24
    cols = 5
    rows = math.ceil(len(files) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)

    for idx, path in enumerate(files):
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_h))
        x = (idx % cols) * thumb_w
        y = (idx // cols) * (thumb_h + label_h)
        sheet.paste(image, (x + (thumb_w - image.width) // 2, y))
        draw.text((x + 4, y + thumb_h + 4), path.name[:24], fill=(0, 0, 0))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(f"Saved contact sheet: {output}")


if __name__ == "__main__":
    main()
