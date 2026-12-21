"""Снимок источников, история изменений и кэш подготовленных документов."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import kb as K
from index import Index
from textproc import tokenize
from .chunking import ChunkingConfig, split
from .pdf import read_pdf

FORMATS = {".txt", ".md", ".csv", ".docx", ".pdf"}
SCHEMA = f"2:{K.CHUNK_MAX}:{K.CHUNK_FIXES}"


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def encode(value):
    if isinstance(value, date):
        return {"_date": value.isoformat()}
    raise TypeError(type(value).__name__)


def decode(value):
    return date.fromisoformat(value["_date"]) if set(value) == {"_date"} else value


def extract(name, raw, ocr, language):
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        pages, methods = read_pdf(raw, ocr, language)
        text = "\n\n".join(pages)
        offsets = []
        start = 0
        for page, method in zip(pages, methods):
            cleaned = K.sanitize(page)[0]
            offsets.append([start, start + len(cleaned), method])
            start += len(cleaned) + 2
        shift = len(text) - len(text.lstrip())
        for row in offsets:
            row[0], row[1] = max(0, row[0]-shift), max(0, row[1]-shift)
        return text, {"pages": offsets}
    if suffix == ".docx":
        text = K.read_docx(raw)
    else:
        if b"\x00" in raw[:4096]:
            raise ValueError(f"Бинарный файл вместо текста: {name}")
        text = K.decode_bytes(raw)
    return text, {}


def sources(source):
    if source.is_dir() or (source.is_file() and source.suffix.lower() == ".zip"):
        yield from K.iter_kb_files(source)
    elif source.is_file():
        yield source.name, source.read_bytes()
    else:
        raise ValueError(f"Источник не найден: {source}")


def records(db, source, stats, ocr, language):
    for name, raw in sources(source):
        if name.endswith(".laws.jsonl"):
            for line in raw.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                act, number = row["act"], row["article"]
                body = row.pop("text")
                if not re.fullmatch(r"\d+(?:\.\d+)*", number) or not body.startswith(f"Статья {number}."):
                    raise ValueError(f"Неверный номер статьи в {name}")
                path = f"laws/{act}-{number}.txt"
                yield path, f"Источник: {act}. Статья {number}\n{body}", row
            continue
        suffix = Path(name).suffix.lower()
        if suffix not in FORMATS:
            stats["skipped"].append(name)
            continue
        key = f"{SCHEMA}:{suffix}:{ocr}:{language}:{digest(raw)}"
        saved = db.execute("SELECT data FROM extracts WHERE id=?", (key,)).fetchone()
        if saved:
            text, meta = json.loads(saved[0])
        else:
            text, meta = extract(name, raw, ocr, language)
            db.execute("INSERT INTO extracts VALUES (?,?)", (key, json.dumps([text, meta], ensure_ascii=False)))
            stats["extracted"] += 1
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").strip()
        if not text:
            stats["skipped"].append(name)
            continue
        yield name, text, meta


def prepare(db, name, text, stats, config):
    legacy = config.strategy == "legacy"
    key = digest(f"{SCHEMA}\0{name}\0{text}")
    if not legacy:
        key = digest(key + config.key())
    row = db.execute("SELECT data FROM prepared WHERE id=?", (key,)).fetchone()
    if row:
        doc, chunks, tokens = json.loads(row[0], object_hook=decode)
        stats["reused"] += 1
        return K.Doc(**doc), [K.Chunk(**c) for c in chunks], tokens
    doc, chunks = K.parse_document(name, text, 0, 0, legacy=legacy)
    if not legacy:
        chunks = split(doc, config, db)
    tokens = [Counter(tokenize(c.search)) for c in chunks]
    payload = [asdict(doc), [asdict(c) for c in chunks], tokens]
    db.execute("INSERT INTO prepared VALUES (?,?)", (key, json.dumps(payload, default=encode, ensure_ascii=False)))
    stats["indexed"] += 1
    return doc, chunks, tokens


def ingest(source: Path, database=None, ocr="auto", language="rus", chunking=None):
    config = chunking or ChunkingConfig()
    if ocr not in ("auto", "always", "off") or not re.fullmatch("[a-zA-Z0-9_+]+", language):
        raise ValueError("Неверные настройки OCR")
    if database:
        database = Path(database).resolve()
        if database == source.resolve() or source.resolve() in database.parents:
            raise ValueError("Храните индекс вне исходного корпуса")
        database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database or ":memory:", timeout=60)) as db, db:
        db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS extracts(id TEXT PRIMARY KEY, data TEXT);
            CREATE TABLE IF NOT EXISTS prepared(id TEXT PRIMARY KEY, data TEXT);
            CREATE TABLE IF NOT EXISTS versions(path TEXT, version INTEGER, hash TEXT, saved TEXT,
                metadata TEXT, body TEXT, PRIMARY KEY(path,version));
            CREATE TABLE IF NOT EXISTS active(path TEXT PRIMARY KEY);
        """)
        stats = dict(extracted=0, indexed=0, reused=0, duplicates=0, deleted=0, skipped=[])
        previous = {r[0] for r in db.execute("SELECT path FROM active")}
        docs, chunks, tokens, meta, seen = [], [], [], {}, {}
        now = datetime.now(timezone.utc).isoformat()
        paths = set()
        for name, text, info in records(db, source, stats, ocr, language):
            content = digest(text)
            identity = (K.is_law(name, text), content)
            if identity in seen:
                meta[seen[identity]]["aliases"].append(name)
                stats["duplicates"] += 1
                continue
            if name in paths:
                raise ValueError(f"Конфликт источников: {name}")
            paths.add(name)
            doc, parts, terms = prepare(db, name, text, stats, config)
            if not parts:
                raise ValueError(f"Не удалось разбить документ: {name}")
            doc.idx = len(docs)
            docs.append(doc)
            for part in parts:
                part.doc, part.idx = doc.idx, len(chunks)
                chunks.append(part)
            tokens.extend(terms)
            old = db.execute("SELECT version,hash,metadata FROM versions WHERE path=? ORDER BY version DESC LIMIT 1",
                             (name,)).fetchone()
            version = old[0] if old else 0
            if not old or old[1] != content or json.loads(old[2]).get("edition") != info.get("edition"):
                version += 1
                db.execute("INSERT INTO versions VALUES(?,?,?,?,?,?)",
                           (name, version, content, now, json.dumps(info, ensure_ascii=False), doc.text))
            seen[identity] = doc.idx
            meta[doc.idx] = {**info, "source": name, "version": version, "sha256": content, "aliases": []}
        if not chunks:
            raise ValueError("База не содержит доступных для поиска документов")
        stats["deleted"] = len(previous - paths)
        db.executemany("DELETE FROM active WHERE path=?", [(v,) for v in previous - paths])
        db.executemany("INSERT INTO active VALUES (?)", [(v,) for v in paths - previous])
        kb = K.KB(docs, chunks)
        return kb, Index(kb, terms=tokens, database=database), meta, stats
