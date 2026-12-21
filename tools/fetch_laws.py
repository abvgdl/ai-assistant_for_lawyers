"""Снимок статей по оглавлению открытой части КонсультантПлюс."""

from __future__ import annotations

import argparse
import html
import json
import re
import tempfile
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import httpx

HOST = "https://www.consultant.ru"
ACTS = {"gk1": ("5142", "ГК РФ"), "tk": ("34683", "ТК РФ"), "152fz": ("61801", "152-ФЗ")}
ROOT = Path(__file__).resolve().parents[1]


def contents(page, number, first, last):
    pattern = rf'<a href="(/document/cons_doc_LAW_{number}/[a-f0-9]{{40}}/)">([^<]+)</a>'
    chapter = ""
    entries = {}
    for path, title in re.findall(pattern, page):
        title = " ".join(html.unescape(title).split())
        if title.lower().startswith("глава "):
            chapter = title
        m = re.match(r"Статья (\d+(?:\.\d+)*)\. ", title)
        if m and first <= int(m[1].split(".")[0]) <= last:
            entries[m[1]] = (chapter, HOST + path)
    missing = set(map(str, range(first, last + 1))) - entries.keys()
    if missing or not entries:
        raise ValueError(f"Неполное оглавление: {sorted(missing)}")
    return entries


class Article(HTMLParser):
    """Только основной текст и заголовок акта. Исключает врезки и комментарии."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.lines = []
        self.buf = None
        self.edition = []

    def handle_starttag(self, tag, attrs):
        if tag == "div":
            self.stack.append(dict(attrs).get("class", "").split())
        if tag == "p" and self.stack and ("document-page__content" in self.stack[-1]
                                           or "document__style" in self.stack[-1]):
            self.buf = []
        if tag == "br" and self.buf is not None:
            self.buf.append(" ")

    def handle_data(self, data):
        if self.stack and "document-page__title-link" in self.stack[-1]:
            self.edition.append(data)
        if self.buf is not None:
            self.buf.append(data)

    def handle_endtag(self, tag):
        if tag == "div" and self.stack:
            self.stack.pop()
        if tag == "p" and self.buf is not None:
            line = " ".join("".join(self.buf).split())
            if line:
                self.lines.append(line)
            self.buf = None


def parse(page, act, number, chapter, url):
    parser = Article()
    parser.feed(page)
    lines = parser.lines
    edition = " ".join("".join(parser.edition).split())
    heading = f"Статья {number}."
    if not edition or not lines or heading not in lines[0]:
        raise ValueError(f"Не удалось проверить заголовок {url}")
    lines[0] = lines[0][lines[0].index(heading):]
    if len(lines) < 2 and "утратил" not in lines[0].lower():
        raise ValueError(f"Пустая статья {url}")
    return dict(act=act, article=number, chapter=chapter, edition=edition, source_url=url,
                fetched_at=datetime.now(timezone.utc).isoformat(), text="\n".join(lines))


def fetch(client, url, cache):
    path = cache / (url.rstrip("/").split("/")[-1] + ".html") if cache else None
    if path and path.exists():
        return path.read_text(encoding="utf8")
    for attempt in range(3):
        time.sleep(0.8 * 2**attempt)
        try:
            response = client.get(url)
            if response.status_code >= 500 and attempt < 2:
                continue
            response.raise_for_status()
            page = response.content.decode("utf8")
            if path:
                path.write_text(page, encoding="utf8")
            return page
        except httpx.TransportError:
            if attempt == 2:
                raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("act", choices=ACTS)
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--cache", type=Path, help="Временная папка для возобновления одной загрузки")
    args = ap.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    dst = args.output or ROOT / "data/rf" / f"{args.act}-{args.first}-{args.last}.laws.jsonl"
    num, act = ACTS[args.act]
    rows = []
    with httpx.Client(timeout=25) as client:
        page = fetch(client, f"{HOST}/document/cons_doc_LAW_{num}/", args.cache)
        for number, (chapter, url) in contents(page, num, args.first, args.last).items():
            rows.append(parse(fetch(client, url, args.cache), act, number, chapter, url))
            print(number, len(rows[-1]["text"]), flush=True)
    if len({r["edition"] for r in rows}) != 1:
        raise ValueError("Обнаружены разные редакции, снимок не обновлён")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=dst.parent, delete=False) as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    Path(f.name).chmod(0o644)
    Path(f.name).replace(dst)
    print(dst, len(rows))


if __name__ == "__main__":
    main()
