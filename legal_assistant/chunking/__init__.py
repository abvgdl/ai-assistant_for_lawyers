"""Offset-first document splitting. All internal intervals are half-open token ranges."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from kb import Chunk, Doc
from .semantic import similarities

TOKENIZER = "unicode-word-punctuation-v1"
TOKEN = re.compile(r"\w+|[^\w\s]")
HEADER = re.compile(r"^(#{1,6}\s+|Раздел\s+|Глава\s+|Статья\s+(\d+(?:\.\d+)*)|Подраздел\s+)", re.I)
NUMBER = re.compile(r"^(\d+(?:\.\d+)*)(?:\.|\))?\s+")
ITEM = re.compile(r"^(\d+(?:\.\d+)*|[а-яёa-z])\)\s*")
ABBR = re.compile(r"(?:\b(?:ст|пп?|ч|см|абз|подп|г|т|д|др|им|руб)|\d+|[А-ЯЁ])\.$")


@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str = "legacy"
    max_tokens: int = 512
    min_tokens: int = 32
    overlap: float = 0.2
    include_heading: bool = False
    parent_tokens: int | None = 1024
    context_tokens: int = 4096
    threshold: float = 0.75
    model: str = "intfloat/multilingual-e5-small"
    revision: str = "main"
    batch_size: int = 32

    def __post_init__(self):
        if self.strategy not in ("legacy", "fixed", "sliding_window", "recursive",
                                 "structural", "semantic", "parent_child"):
            raise ValueError("Неизвестная стратегия")
        for n in (self.max_tokens, self.min_tokens, self.context_tokens, self.batch_size):
            if type(n) is not int or n < 1:
                raise ValueError("Размер должен быть целым и положительным")
        if not 0 <= self.overlap < 1 or not -1 <= self.threshold <= 1:
            raise ValueError("Некорректные overlap или threshold")
        if self.strategy == "semantic" and self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens > max_tokens")
        if self.strategy == "parent_child" and self.parent_tokens is not None:
            if type(self.parent_tokens) is not int or self.parent_tokens < self.max_tokens:
                raise ValueError("Недопустимый размер родителя")

    def key(self):
        params = asdict(self)
        del params["context_tokens"]
        return json.dumps(["split-v1", TOKENIZER, params], sort_keys=True)


def windows(a, b, size, overlap=0):
    while a < b:
        yield a, min(a + size, b)
        if a + size >= b:
            break
        a += size - int(size * overlap)


def boundaries(doc, tokens):
    """Record hierarchy at line starts and separator strength before each token."""
    levels, paths, parts = {}, {}, {}
    article, point, sub = "", "", ""
    for i, token in enumerate(tokens):
        gap = doc.text[tokens[i-1].end():token.start()] if i else "\n"
        if "\n" not in gap:
            if gap:
                tail = doc.text[max(0, tokens[i-1].end()-16):tokens[i-1].end()]
                levels[i] = 2 if tail.endswith(("!", "?", ".")) and not ABBR.search(tail) else 1
            continue
        line = doc.text[token.start():doc.text.find("\n", token.start()) if "\n" in doc.text[token.start():] else None].strip()
        header, number, item = HEADER.match(line), NUMBER.match(line), ITEM.match(line)
        levels[i] = 3
        if header:
            prefix = header[1].strip().lower()
            depth = (len(prefix) if prefix.startswith("#") else
                     4 if header[2] else {"раздел": 1, "подраздел": 2, "глава": 3}[prefix])
            parts = {k: v for k, v in parts.items() if k < depth}
            parts[depth] = line
            article, point, sub = header[2] or "", "", ""
            levels[i] = 5
        elif item:
            sub = item[1]
            levels[i] = 4
        elif number or re.match(r"^(Часть|Пункт)\s+\d+", line, re.I):
            point = number[1] if number else re.search(r"\d+(?:\.\d+)*", line)[0]
            sub = ""
            levels[i] = 4
            if doc.kind == "company":
                depth = 10 + point.count(".")
                parts = {k: v for k, v in parts.items() if k < depth}
                if len(line) < 100:
                    parts[depth] = line
                    if depth == 10:
                        levels[i] = 5
        paths[i] = (" / ".join(parts.values()), article, point, sub)
    return levels, paths


def natural(a, b, size, levels):
    while b - a > size:
        end = max(range(a+1, a+size+1), key=lambda j: (levels.get(j, 0), j))
        yield a, end
        a = end
    if a < b:
        yield a, b


def groups(n, levels, depth):
    a = 0
    for i, level in levels.items():
        if i and level >= depth:
            yield a, i
            a = i
    if a < n:
        yield a, n


def split(doc: Doc, config: ChunkingConfig, db=None) -> list[Chunk]:
    if config.strategy == "legacy":
        raise ValueError("Legacy splitting is part of kb.parse_document")
    tokens = list(TOKEN.finditer(doc.text))
    n, size, mode = len(tokens), config.max_tokens, config.strategy
    if not n:
        return []
    levels, paths = boundaries(doc, tokens)

    def span(a, b):
        return tokens[a].start(), tokens[b-1].end()

    def ranges():
        if mode == "parent_child":
            parents = (windows(0, n, config.parent_tokens) if config.parent_tokens
                       else groups(n, levels, 5))
            for a, b in parents:
                for i, j in windows(a, b, size):
                    yield i, j, span(a, b)
            return
        if mode == "structural":
            cuts = (pair for a, b in groups(n, levels, 4) for pair in natural(a, b, size, levels))
        elif mode == "recursive":
            cuts = natural(0, n, size, levels)
        elif mode == "semantic":
            sentences = list(groups(n, levels, 2))
            texts = [doc.text[slice(*span(a, b))] for a, b in sentences]
            scores = similarities(texts, config, db)
            start = 0
            for (i, _), score in zip(sentences[1:], scores):
                if score < config.threshold and min(i-start, n-i) >= config.min_tokens:
                    yield from ((a, b, None) for a, b in natural(start, i, size, levels))
                    start = i
            cuts = natural(start, n, size, levels)
        else:
            cuts = windows(0, n, size, config.overlap if mode == "sliding_window" else 0)
        for a, b in cuts:
            yield a, b, None

    prefix = hashlib.sha256((config.key() + "\0" + doc.path + "\0" + doc.text).encode()).hexdigest()
    chunks = []
    lines = iter(paths)
    next_line = next(lines, n)
    for order, (a, b, parent) in enumerate(ranges()):
        while next_line <= a:
            section, article, point, sub = paths[next_line]
            next_line = next(lines, n)
        start, end = span(a, b)
        text = doc.text[start:end]
        clause = " ".join(x for x in (f"п. {point}" if point else "", f"пп. {sub}" if sub else "") if x)
        search = "\n".join(filter(None, (doc.title, section, clause, text))) if config.include_heading else text
        chunks.append(Chunk(order, doc.idx, doc.label, text, order, search, start, end,
                            clause or None, point or None, bool(sub), strategy=mode, token_count=b-a,
                            section=section, article=article, chunk_id=f"{prefix}:{start}:{end}",
                            parent_id=f"{prefix}:p:{parent[0]}:{parent[1]}" if parent else None,
                            parent_start=parent[0] if parent else None, parent_end=parent[1] if parent else None))
    return chunks
