from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


SEARCH_TERMS = [
    "exam classroom student writing paper",
    "student writing exam papers",
    "school desk exam paper",
    "students classroom writing paper",
    "student desk book paper",
    "study desk book paper phone",
    "mobile phone desk book paper",
    "smartphone study desk book",
    "exam booklet questions",
    "student writing classroom desk",
]


CATEGORY_TITLES = [
    "Category:Exam papers",
    "Category:School desks",
]


ACCEPT_KEYWORDS = {
    "answer",
    "book",
    "booklet",
    "class",
    "classroom",
    "college",
    "desk",
    "education",
    "exam",
    "examination",
    "learning",
    "mobile",
    "notebook",
    "paper",
    "phone",
    "question",
    "school",
    "smartphone",
    "student",
    "study",
    "test",
    "writing",
}


REJECT_KEYWORDS = {
    "bikini",
    "carnival",
    "church",
    "costume",
    "crucifix",
    "dance",
    "festival",
    "god",
    "idol",
    "jesus",
    "marriage",
    "museum",
    "party",
    "religious",
    "sculpture",
    "statue",
    "temple",
    "wedding",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a small curated Wikimedia Commons set of exam-like images."
    )
    parser.add_argument("--output", default="dataset_yolo/images/unlabeled_exam_like")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--thumb-width", type=int, default=1280)
    return parser.parse_args()


def commons_query(params: dict[str, object]) -> dict[str, object]:
    query = urlencode({**params, "format": "json", "formatversion": 2})
    request = Request(
        f"{COMMONS_API}?{query}",
        headers={"User-Agent": "NEW_HPE_PROJECT dataset prep/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def download_file(url: str, destination: Path) -> None:
    request = Request(
        url,
        headers={"User-Agent": "NEW_HPE_PROJECT dataset prep/1.0"},
    )
    with urlopen(request, timeout=60) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def search_pages(term: str, limit: int) -> list[dict[str, object]]:
    data = commons_query(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": term,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": 1280,
        }
    )
    return data.get("query", {}).get("pages", [])


def category_pages(category_title: str, limit: int) -> list[dict[str, object]]:
    data = commons_query(
        {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category_title,
            "gcmtype": "file",
            "gcmlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": 1280,
        }
    )
    return data.get("query", {}).get("pages", [])


def clean_filename(title: str) -> str:
    name = title.removeprefix("File:")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    if not name:
        name = "commons_image.jpg"
    return name[:150]


def text_for_filter(page: dict[str, object]) -> str:
    title = str(page.get("title", ""))
    imageinfo = (page.get("imageinfo") or [{}])[0]
    metadata = imageinfo.get("extmetadata", {}) if isinstance(imageinfo, dict) else {}
    description = ""
    if isinstance(metadata, dict):
        raw_description = metadata.get("ImageDescription", {})
        if isinstance(raw_description, dict):
            description = str(raw_description.get("value", ""))
    return f"{title} {description}".lower()


def is_exam_like(page: dict[str, object]) -> bool:
    text = text_for_filter(page)
    if any(keyword in text for keyword in REJECT_KEYWORDS):
        return False
    return any(keyword in text for keyword in ACCEPT_KEYWORDS)


def image_url(page: dict[str, object]) -> str | None:
    imageinfo = (page.get("imageinfo") or [{}])[0]
    if not isinstance(imageinfo, dict):
        return None
    mime = str(imageinfo.get("mime", ""))
    if not mime.startswith("image/"):
        return None
    return str(imageinfo.get("thumburl") or imageinfo.get("url") or "")


def main() -> None:
    args = parse_args()
    output_dir = (ROOT / args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pages_by_title: dict[str, dict[str, object]] = {}
    per_query_limit = max(args.limit, 20)

    for category_title in CATEGORY_TITLES:
        for page in category_pages(category_title, per_query_limit):
            pages_by_title[str(page.get("title"))] = page

    for term in SEARCH_TERMS:
        for page in search_pages(term, per_query_limit):
            pages_by_title[str(page.get("title"))] = page

    selected: list[dict[str, object]] = []
    for page in pages_by_title.values():
        if len(selected) >= args.limit:
            break
        if not is_exam_like(page):
            continue
        url = image_url(page)
        if not url:
            continue
        selected.append(page)

    manifest_rows: list[dict[str, str]] = []
    for index, page in enumerate(selected, start=1):
        url = image_url(page)
        if not url:
            continue
        title = str(page.get("title", f"image_{index}.jpg"))
        filename = f"{index:03d}_{clean_filename(title)}"
        if not Path(filename).suffix:
            filename += ".jpg"
        destination = output_dir / filename
        try:
            download_file(url, destination)
        except OSError as exc:
            print(f"Skipping {title}: {exc}")
            continue

        manifest_rows.append(
            {
                "filename": destination.name,
                "title": title,
                "source_url": f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}",
                "download_url": url,
            }
        )
        print(f"Downloaded {destination.name}")

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "title", "source_url", "download_url"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Downloaded {len(manifest_rows)} exam-like review images.")
    print(f"Output: {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
