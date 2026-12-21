"""Постраничное извлечение текста. Poppler и Tesseract работают локально."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args):
    try:
        result = subprocess.run(args, capture_output=True, timeout=120, check=True,
                                env={**os.environ, "LC_ALL": "C", "OMP_THREAD_LIMIT": "1"})
    except FileNotFoundError as exc:
        raise ValueError(f"Не найден {args[0]}. Установите poppler-utils и tesseract-ocr-rus") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Ошибка {args[0]}: {(exc.stderr or b'')[:200].decode('utf8', 'replace')}") from exc
    return result.stdout.decode("utf8")


def recognize(image, language):
    if shutil.which("tesseract"):
        return run("tesseract", str(image), "stdout", "-l", language)
    # Дополнительный вариант для macOS с бинарным wheel tesserocr.
    script = """import sys, tesserocr
with tesserocr.PyTessBaseAPI(path=sys.argv[1], lang=sys.argv[2]) as api:
    api.SetImageFile(sys.argv[3])
    print(api.GetUTF8Text())
"""
    if not os.getenv("TESSDATA_PREFIX"):
        raise ValueError("Для сканов установите Tesseract и языковые данные rus")
    return run(sys.executable, "-c", script, os.environ["TESSDATA_PREFIX"], language, str(image))


def read_pdf(raw: bytes, mode: str, language: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.pdf"
        path.write_bytes(raw)
        info = run("pdfinfo", str(path))
        count = re.search(r"^Pages:\s+(\d+)", info, re.M)
        if not count or not 1 <= int(count[1]) <= 500:
            raise ValueError("PDF должен содержать от 1 до 500 страниц")
        n = int(count[1])
        pages = [""] * n
        if mode != "always":
            pages = run("pdftotext", "-enc", "UTF-8", str(path), "-").split("\f")
            if len(pages) == n + 1 and not pages[-1].strip():
                pages.pop()
            if len(pages) != n:
                raise ValueError("Количество извлечённых страниц не совпадает с PDF")
        methods = []
        for i, text in enumerate(pages):
            native = text.strip()
            method = "text"
            if mode == "always" or (mode == "auto" and sum(ch.isalnum() for ch in native) < 20):
                target = Path(tmp) / "scan"
                run("pdftoppm", "-f", str(i+1), "-l", str(i+1), "-singlefile", "-scale-to", "3000",
                    "-gray", "-png", str(path), str(target))
                scanned = recognize(target.with_suffix(".png"), language).strip()
                if len(scanned) > len(native):
                    native, method = scanned, "ocr"
            pages[i] = native
            methods.append(method if native else "empty")
        if not any(pages):
            raise ValueError("В PDF не найден текст. Проверьте OCR и язык распознавания")
        return pages, methods
