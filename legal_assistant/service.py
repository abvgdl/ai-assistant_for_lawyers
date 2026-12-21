"""Фасад ядра для веб-части: один класс LegalAssistant и JSON-контракт (docs/integration.md).

    from assistant import LegalAssistant
    bot = LegalAssistant()
    bot.warmup()
    res = bot.answer([{"role": "user", "content": "Какая арендная плата по договору с «Северным Складом»?"}])
    res.to_dict()

Ответ строится тем же конвейером (pipeline.answer_one), что и submission.csv в пакетном режиме: на одинаковый
диалог — одинаковый текст. Зависимости — только стандартная библиотека и httpx. Исключений наружу не бросает.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Callable

import config
import pipeline
from kb import find_kb
from llm import ModelClient
from .corpus import Corpus

CONTRACT_VERSION = "1.1"

_SETTINGS_KEYS = {
    "LLM_BASE_URL", "BASE_URL", "OPENAI_BASE_URL", "LLM_API_KEY", "OPENAI_API_KEY",
    "EMBEDDER_API_KEY", "RERANKER_API_KEY", "LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL",
    "EMB_MODEL", "RERANKER_MODEL", "MAX_WORKERS", "TEMPERATURE", "MAX_TOKENS",
}


class LegalAssistant:
    """Фасад одного корпуса. Переданный клиент остаётся во владении вызывающего кода."""

    def __init__(self, overrides: dict | None = None, answer_timeout: float = 60.0, degrade_recheck: float = 300.0,
                 debug: bool = False, *, source: Path | None = None, client: ModelClient | None = None,
                 database: Path | None = None, ocr: str = "auto", language: str = "rus") -> None:
        values = overrides or {}
        if client is not None and _SETTINGS_KEYS.intersection(values):
            raise ValueError("Настройки моделей уже заданы в client")
        self._late_overrides = sorted(set(values) - _SETTINGS_KEYS - {"DATA_DIR"})
        self._data_dir = Path(values["DATA_DIR"]) if values.get("DATA_DIR") else None
        self._source = source
        self._ingestion = dict(database=database, ocr=ocr, language=language)
        self._owns_client = client is None
        self.client = client or ModelClient(config.ModelSettings.from_env(values))
        self.answer_timeout = float(answer_timeout)
        self.degrade_recheck = float(degrade_recheck)
        self.debug = debug
        self._lock = threading.Lock()
        self._corpus = None
        self._degraded_since: float | None = None
        self._llm_ok: bool | None = None
        self._warm_error: str | None = None
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="legal-answer")

    # ------------------------------------------------------------------ загрузка
    def warmup(self) -> dict:
        """Загрузка базы, BM25 и эмбеддингов (до ~60 с при первом запуске). Повторный вызов ничего не делает."""
        with self._lock:
            if self._corpus is None:
                try:
                    with self.client.activate(), config.web_request():
                        source = self._source
                        if source is None and self._data_dir is not None:
                            source = find_kb(self._data_dir)
                            if source is None:
                                raise ValueError("В DATA_DIR нет базы знаний")
                        corpus = Corpus(source, **self._ingestion)
                        if self._source is None:
                            corpus.metadata.clear()
                            corpus.kb.demo_references = True
                        idx = corpus.index
                        if self.client.settings.base_url:
                            if not (config.PREBUILT_INDEX and idx.load_prebuilt().get("used")):
                                idx.build_dense(cap=60.0)
                    self._corpus = corpus
                    self._warm_error = None
                except Exception as exc:  # noqa: BLE001
                    self._warm_error = f"{type(exc).__name__}: {exc}"[:300]
        return self.health()

    def _ready(self) -> bool:
        if self._corpus is None:
            self.warmup()
        return self._corpus is not None

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ ответы
    @staticmethod
    def to_platform_text(messages: list[dict]) -> str:
        """История в формате чата → строка в формате платформы («Пользователь: … / Ассистент: …»).
        Один вопрос без истории передаётся как есть — так же, как в questions.csv."""
        turns = [m for m in messages if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
        while turns and turns[-1]["role"] != "user":
            turns.pop()
        if len(turns) == 1:
            return str(turns[0]["content"]).strip()
        return "\n".join(("Пользователь: " if m["role"] == "user" else "Ассистент: ") + str(m["content"]).strip()
                         for m in turns)

    def answer(self, messages: list[dict], on_stage: Callable[[str], None] | None = None):
        """Диалог в формате чата [{"role": "user"|"assistant", "content": "…"}] → Result."""
        try:
            text = self.to_platform_text(messages or [])
        except Exception:  # noqa: BLE001
            text = ""
        return self.answer_text(text, on_stage)

    def answer_text(self, question_text: str, on_stage: Callable[[str], None] | None = None):
        """Вопрос в формате платформы (как в questions.csv) → Result."""
        t0 = time.monotonic()
        if not str(question_text or "").strip():
            return self._error("empty_question", "Пустой вопрос", t0)
        try:
            if not self._ready():
                return self._error("kb_unavailable", f"База знаний не загружена: {self._warm_error or 'нет документов'}",
                                   t0)
            self._recheck_degradation()
            deadline = time.monotonic() + self.answer_timeout
            fut = self._pool.submit(self._answer_with_deadline, question_text, on_stage, deadline)
            try:
                res = fut.result(timeout=max(0.0, deadline - time.monotonic()))
            except FutureTimeout:
                # Ещё не начатая задача отменяется; начатая упирается в дедлайн запроса и скоро освобождает поток.
                fut.cancel()
                self._llm_ok = False
                return self._error("timeout", f"Ответ не получен за {self.answer_timeout:.0f} с", t0)
            if res.status != "error":
                self._llm_ok = True
            else:
                self._llm_ok = False
            res.contract_version = CONTRACT_VERSION
            return res
        except Exception as exc:  # noqa: BLE001 — исключения наружу не выпускаем
            return self._error("internal_error", type(exc).__name__, t0)

    def _answer_with_deadline(self, question_text: str, on_stage, deadline: float):
        corpus = self._corpus
        with self.client.activate(), config.web_request(deadline + 2.0):
            return pipeline.answer(corpus.kb, corpus.index, question_text, 4, on_stage, self.debug, corpus.ids)

    def _error(self, code: str, message: str, t0: float):
        res = pipeline.Result(text="Не удалось сформировать ответ по базе знаний. Попробуйте ещё раз позже.",
                                    status="error", warnings=[{"code": code, "message": message}],
                                    timing_ms={"total": round((time.monotonic() - t0) * 1000)})
        res.contract_version = CONTRACT_VERSION
        return res

    def _recheck_degradation(self) -> None:
        """Флаги деградации ядра (реранкер отключён, компактный режим и т. п.) в веб-режиме не залипают:
        через degrade_recheck секунд режимы снова пробуются."""
        f = self.client.state.flags
        degraded = f.rerank_off or f.compact or f.minimal or f.tiny or f.chat_fail_streak >= 6
        now = time.monotonic()
        if not degraded:
            self._degraded_since = None
            return
        if self._degraded_since is None:
            self._degraded_since = now
        elif now - self._degraded_since >= self.degrade_recheck:
            with f.lock:
                f.rerank_off = f.compact = f.minimal = f.tiny = False
                f.rerank_fail = f.rerank_streak = f.chat_fail_streak = 0
            self._degraded_since = None

    # ------------------------------------------------------------------ документы
    def search(self, query: str, limit: int = 5, kind: str | None = None) -> list[dict]:
        """Поиск в прогретом корпусе без вызова чат-модели."""
        if not self._ready():
            raise RuntimeError("База знаний не загружена")
        return self._corpus.search(query, limit, kind)

    def list_documents(self) -> list[dict]:
        return self._corpus.list_documents() if self._ready() else []

    def get_document(self, doc_id: str) -> dict | None:
        doc = self._corpus.get_document(doc_id) if self._ready() else None
        return {**doc, "contract_version": CONTRACT_VERSION} if doc else None

    # ------------------------------------------------------------------ состояние
    def health(self) -> dict:
        c = self.client.settings
        f = self.client.state.flags
        corpus = self._corpus
        kb = corpus.kb if corpus else None
        return {
            "contract_version": CONTRACT_VERSION, "mode": "web",
            "kb_loaded": kb is not None and bool(kb.docs), "kb_error": self._warm_error,
            "documents": len(kb.docs) if kb else 0, "chunks": len(kb.chunks) if kb else 0,
            "dense_index": bool(corpus is not None and corpus.index.vecs is not None),
            "llm_configured": bool(c.base_url and c.api_key), "llm_last_ok": self._llm_ok,
            "model": c.model, "rerank_enabled": not f.rerank_off,
            "degraded": {"rerank_off": f.rerank_off, "compact": f.compact, "minimal": f.minimal, "tiny": f.tiny},
            "answer_timeout_sec": self.answer_timeout, "late_overrides_ignored": self._late_overrides,
        }
