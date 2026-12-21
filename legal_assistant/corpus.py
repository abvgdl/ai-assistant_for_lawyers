"""Локальный корпус и операции чтения, общие для чата и инструментов поиска."""

from __future__ import annotations

from pathlib import Path

import kb as K
from index import Index
from .ingestion import ingest


class Corpus:
    """Один снимок базы. Создание и поиск по BM25 не обращаются к провайдеру моделей."""

    def __init__(self, source: Path | None = None, *, database=None, ocr="auto", language="rus"):
        self.metadata, self.stats = {}, {}
        if source is None:
            self.kb = K.build_kb()
            if not self.kb.chunks:
                raise ValueError("База не содержит доступных для поиска документов")
            self.index = Index(self.kb)
        else:
            self.kb, self.index, self.metadata, self.stats = ingest(Path(source), database, ocr, language)
        self.ids = K.doc_ids(self.kb)
        self._by_id = {sid: self.kb.docs[i] for i, sid in self.ids.items()}

    def search(self, query: str, limit: int = 5, kind: str | None = None) -> list[dict]:
        """Вернуть дословные выдержки, проверяемые через get_document по смещениям."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Нужен непустой запрос")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit должен быть целым числом от 1 до 20")
        if kind not in (None, "company", "law"):
            raise ValueError("kind должен быть company или law")
        hits = []
        for idx, score in self.index.bm25(query):
            chunk = self.kb.chunks[idx]
            doc = self.kb.docs[chunk.doc]
            if kind and doc.kind != kind:
                continue
            if not 0 <= chunk.start < chunk.end <= len(doc.text):
                continue
            info = self.metadata.get(doc.idx, {})
            pages = [i for i, (start, end, _) in enumerate(info.get("pages", []), 1)
                     if start < chunk.end and end > chunk.start and end > start]
            hits.append({
                **{k: v for k, v in info.items() if k not in ("pages", "aliases")},
                **({"pages": pages} if pages else {}),
                "doc_id": self.ids[doc.idx], "title": doc.title, "kind": doc.kind,
                "clause": chunk.clause, "start": chunk.start, "end": chunk.end,
                "quote": doc.text[chunk.start:chunk.end], "bm25": score,
            })
            if len(hits) == limit:
                break
        return hits

    def _metadata(self, d: K.Doc) -> dict:
        info = self.metadata.get(d.idx, {})
        status = d.status
        if d.kind == "law" and not status:
            status = info.get("edition", "редакция не проверена") if info else "действующая редакция"
        return {
            **info, "doc_id": self.ids[d.idx], "title": d.title, "label": d.label, "kind": d.kind,
            "type": K.doc_type(d), "status": status,
            "valid_from": d.valid_from.isoformat() if d.valid_from else None,
            "valid_to": d.valid_to.isoformat() if d.valid_to else None,
            "export_date": d.export_date or None,
            "related": [self.ids[o.idx] for o in K.related_docs(self.kb, d)] if d.kind == "company" else [],
            "has_removed_instructions": bool(d.removed),
        }

    def list_documents(self) -> list[dict]:
        return [self._metadata(d) for d in self.kb.docs]

    def get_document(self, doc_id: str) -> dict | None:
        d = self._by_id.get(doc_id)
        if d is None:
            return None
        markup = K.doc_markup(d)
        return {**self._metadata(d), "text": d.text,
                "clauses": [{k: c[k] for k in ("clause", "start", "end", "title")} for c in K.doc_clauses(d)],
                "edition_notes": markup["edition_notes"], "removed_instructions": markup["removed_instructions"]}
