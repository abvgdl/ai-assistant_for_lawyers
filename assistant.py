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

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Callable

CONTRACT_VERSION = "1.1"

_CORE_MODULES = ("config", "textproc", "dates", "kb", "runtime", "llm", "dialog", "index", "prompts", "checks", "refs",
                 "retrieval", "answering", "result", "pipeline")


class LegalAssistant:
    """Ядро юридического ассистента для веб-интерфейса.

    overrides — переменные окружения ядра (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, DATA_DIR, …), применяются до
    первой загрузки ядра в процессе. answer_timeout — предельное время одного ответа, с. degrade_recheck — через
    сколько секунд снова пробовать отключённые из-за сбоев режимы (реранкер, полный контекст).
    """

    def __init__(self, overrides: dict | None = None, answer_timeout: float = 60.0, degrade_recheck: float = 300.0,
                 debug: bool = False, *, source: Path | None = None) -> None:
        import sys
        already = [m for m in _CORE_MODULES if m in sys.modules]
        if overrides and already:
            # Настройки ядра читаются при импорте: поздние overrides не подействуют — честно сообщаем в health().
            self._late_overrides = sorted(overrides)
        else:
            self._late_overrides = []
            for k, v in (overrides or {}).items():
                os.environ[k] = str(v)
        import config
        import pipeline
        import runtime
        self._config, self._pipeline, self._runtime = config, pipeline, runtime
        self._source = source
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
                    from corpus import Corpus
                    with self._config.web_request():
                        corpus = Corpus(self._source)
                        idx = corpus.index
                        if self._config.API_BASE:
                            if not (self._config.PREBUILT_INDEX and idx.load_prebuilt().get("used")):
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
        with self._config.web_request(deadline + 2.0):
            return self._pipeline.answer(corpus.kb, corpus.index, question_text, 4, on_stage, self.debug, corpus.ids)

    def _error(self, code: str, message: str, t0: float):
        res = self._pipeline.Result(text="Не удалось сформировать ответ по базе знаний. Попробуйте ещё раз позже.",
                                    status="error", warnings=[{"code": code, "message": message}],
                                    timing_ms={"total": round((time.monotonic() - t0) * 1000)})
        res.contract_version = CONTRACT_VERSION
        return res

    def _recheck_degradation(self) -> None:
        """Флаги деградации ядра (реранкер отключён, компактный режим и т. п.) в веб-режиме не залипают:
        через degrade_recheck секунд режимы снова пробуются."""
        f = self._runtime.FLAGS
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
    def list_documents(self) -> list[dict]:
        return self._corpus.list_documents() if self._ready() else []

    def get_document(self, doc_id: str) -> dict | None:
        doc = self._corpus.get_document(doc_id) if self._ready() else None
        return {**doc, "contract_version": CONTRACT_VERSION} if doc else None

    # ------------------------------------------------------------------ состояние
    def health(self) -> dict:
        c = self._config
        f = self._runtime.FLAGS
        corpus = self._corpus
        kb = corpus.kb if corpus else None
        return {
            "contract_version": CONTRACT_VERSION, "mode": "web",
            "kb_loaded": kb is not None and bool(kb.docs), "kb_error": self._warm_error,
            "documents": len(kb.docs) if kb else 0, "chunks": len(kb.chunks) if kb else 0,
            "dense_index": bool(corpus is not None and corpus.index.vecs is not None),
            "llm_configured": bool(c.API_BASE and c.LLM_KEY), "llm_last_ok": self._llm_ok,
            "model": c.LLM_MODEL, "rerank_enabled": not f.rerank_off,
            "degraded": {"rerank_off": f.rerank_off, "compact": f.compact, "minimal": f.minimal, "tiny": f.tiny},
            "answer_timeout_sec": self.answer_timeout, "late_overrides_ignored": self._late_overrides,
        }
