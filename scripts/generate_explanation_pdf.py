from __future__ import annotations

import argparse
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "video_input_to_prediction_explanation.md"
TARGET = ROOT / "outputs" / "video_input_to_prediction_explanation.pdf"

PAGE_WIDTH = 595
PAGE_HEIGHT = 842
LEFT = 52
RIGHT = 52
TOP = 54
BOTTOM = 48
CONTENT_WIDTH = PAGE_WIDTH - LEFT - RIGHT


def pdf_text(value: str) -> bytes:
    value = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return value.encode("latin-1", "replace")


def wrap_line(value: str, font_size: float, code: bool = False) -> list[str]:
    char_width = 0.60 if code else 0.52
    width = max(20, int(CONTENT_WIDTH / (font_size * char_width)))
    return textwrap.wrap(
        value,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]


def parse_markdown(path: Path) -> list[tuple[str, str, float, float, float]]:
    items: list[tuple[str, str, float, float, float]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    in_code = False
    for raw in lines:
        line = raw.rstrip()
        if line.startswith("%"):
            continue
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if not line.strip():
            items.append(("space", "", 0, 0, 6))
            continue
        if in_code or line.startswith("    "):
            content = line[4:] if line.startswith("    ") else line
            for part in wrap_line(content, 9, code=True):
                items.append(("text", part, 0, 9, 12))
            continue
        if line.startswith("# "):
            items.append(("heading", line[2:].strip(), 0, 16, 24))
            continue
        if line.startswith("## "):
            items.append(("heading", line[3:].strip(), 0, 13, 20))
            continue
        if line.startswith("- "):
            content = "- " + line[2:].strip()
            for index, part in enumerate(wrap_line(content, 10.5)):
                items.append(("text", part, 0 if index == 0 else 14, 10.5, 14))
            continue
        for part in wrap_line(line, 10.5):
            items.append(("text", part, 0, 10.5, 14))
    return items


def make_pages(items: list[tuple[str, str, float, float, float]]) -> list[list[str]]:
    pages: list[list[str]] = []
    current: list[str] = []
    y = PAGE_HEIGHT - TOP

    def new_page() -> None:
        nonlocal current, y
        if current:
            pages.append(current)
        current = []
        y = PAGE_HEIGHT - TOP

    for kind, text, indent, font_size, leading in items:
        needed = leading
        if y - needed < BOTTOM:
            new_page()
        if kind == "space":
            y -= leading
            continue
        font = "F2" if kind == "heading" else ("F3" if font_size == 9 else "F1")
        x = LEFT + indent
        current.append(f"BT /{font} {font_size:g} Tf {x:g} {y:g} Td ({pdf_text(text).decode('latin-1')}) Tj ET")
        y -= leading
    if current:
        pages.append(current)
    return pages


def build_pdf(pages: list[list[str]], target: Path) -> None:
    objects: list[bytes] = []

    def add(value: str | bytes) -> int:
        objects.append(value.encode("latin-1") if isinstance(value, str) else value)
        return len(objects)

    font_regular = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    font_mono = add("<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    page_ids: list[int] = []
    content_ids: list[int] = []

    for page_lines in pages:
        stream = "\n".join(page_lines).encode("latin-1", "replace")
        content_id = add(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream")
        content_ids.append(content_id)
        page_ids.append(0)

    pages_id = add(b"")
    for index, content_id in enumerate(content_ids):
        page_id = add(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R /F3 {font_mono} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids[index] = page_id

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("latin-1"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode("latin-1")
    )
    target.write_bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a simple PDF from the project explanation markdown.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()
    args.target.parent.mkdir(parents=True, exist_ok=True)
    items = parse_markdown(args.source)
    pages = make_pages(items)
    build_pdf(pages, args.target)
    print(f"Created {args.target} ({args.target.stat().st_size} bytes, {len(pages)} pages)")


if __name__ == "__main__":
    main()
