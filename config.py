"""Настройки ядра из окружения, константы, общий дедлайн, журнал и отладочный дамп."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


T0 = time.monotonic()


def log(msg: str) -> None:
    print(f"[{time.monotonic() - T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return default if not value or value == name else value


def env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(float(env(name)))))
    except ValueError:
        return default


def env_float(name: str, default: float, low: float = 0.0, high: float = 2.0) -> float:
    try:
        return max(low, min(high, float(env(name))))
    except ValueError:
        return default


DATA_DIR = Path(env("DATA_DIR", "data"))


@dataclass(frozen=True)
class ModelSettings:
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    embed_key: str = field(default="", repr=False)
    rerank_key: str = field(default="", repr=False)
    model: str = "deepseek/deepseek-v4.1-flash"
    embed_model: str = "baai/bge-m3"
    rerank_model: str = "Qwen/Qwen3-Reranker-8B"
    workers: int = 2
    temperature: float = 0.0
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        if not 1 <= self.workers <= 16 or not 128 <= self.max_tokens <= 8192 or not 0 <= self.temperature <= 2:
            raise ValueError("Недопустимые параметры workers, max_tokens или temperature")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        object.__setattr__(self, "embed_key", self.embed_key or self.api_key)
        object.__setattr__(self, "rerank_key", self.rerank_key or self.api_key)

    @classmethod
    def from_env(cls, overrides: dict | None = None) -> ModelSettings:
        values = overrides or {}

        def read(*names: str, default: str = "") -> str:
            source = values if any(name in values for name in names) else os.environ
            for name in names:
                if source.get(name) is not None:
                    value = str(source[name]).strip()
                    if value and value != name:
                        return value
            return default

        def number(name, default, low, high):
            try:
                return type(default)(max(low, min(high, float(read(name)))))
            except (ValueError, OverflowError):
                return default

        url_names = ("LLM_BASE_URL", "BASE_URL", "OPENAI_BASE_URL")
        key_names = ("LLM_API_KEY", "OPENAI_API_KEY")
        # Не отправлять ключи из окружения на подменённый адрес.
        explicit = any(k in values for k in url_names + key_names)

        def secret(*names):
            if explicit and not any(k in values for k in names):
                return ""
            return read(*names)

        key = secret(*key_names)
        return cls(
            base_url=read(*url_names), api_key=key,
            embed_key=secret("EMBEDDER_API_KEY"), rerank_key=secret("RERANKER_API_KEY"),
            model=read("LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL", default=cls.model),
            embed_model=read("EMB_MODEL", default=cls.embed_model),
            rerank_model=read("RERANKER_MODEL", default=cls.rerank_model),
            workers=number("MAX_WORKERS", cls.workers, 1, 16),
            temperature=number("TEMPERATURE", cls.temperature, 0.0, 2.0),
            max_tokens=number("MAX_TOKENS", cls.max_tokens, 128, 8192),
        )


# Совместимость с пакетным запуском и инструментами оценки.
MODELS = ModelSettings.from_env()
API_BASE, LLM_KEY = MODELS.base_url, MODELS.api_key
EMBED_KEY, RERANK_KEY = MODELS.embed_key, MODELS.rerank_key
LLM_MODEL, EMB_MODEL, RERANKER_MODEL = MODELS.model, MODELS.embed_model, MODELS.rerank_model
MAX_WORKERS, TEMPERATURE, MAX_TOKENS = MODELS.workers, MODELS.temperature, MODELS.max_tokens
TOP_K_ENV = env_int("TOP_K", 0, 0, 200)
RERANK_N_ENV = env_int("RERANKER_TOP_N", 0, 0, 100)

# Платформа даёт 20 минут; оставляем запас на запуск контейнера и запись файла.
TIME_BUDGET = env_int("SOLUTION_TIME_BUDGET", 16 * 60 + 30, 30, 3600)
DEADLINE = T0 + TIME_BUDGET

CANDIDATES = min(40, max(30, TOP_K_ENV))          # кандидатов из гибридного поиска в реранкер
LAW_TOP = min(14, max(8, RERANK_N_ENV))           # фрагментов законов в контексте
LAW_BUDGET_CHARS = 12000                          # объём текста законов в контексте (полный режим)
SMALL_LAW_CHARS = 7000                            # короткая статья закона идёт в контекст целиком
COMPANY_FULL_LIMIT = 45000                        # до этого объёма документы компании идут целиком
COMPANY_TOP_DOCS = 4                              # B22: документов компании по поиску на полном уровне (+ связанные)
CHUNK_MAX = 1600                                  # максимальная длина фрагмента закона
ANSWER_MAX_CHARS = 3000

OUTPUT_FILE = "submission.csv"
DEBUG = env("SOLUTION_DEBUG", "") == "1"   # локальная отладка: пишет debug.jsonl с контекстом и черновиками
DEBUG_LOCK = threading.Lock()

# Доработка 7.5: блоки PLATFORM PROBE и RUN STATS в stderr (ответы не меняет). SOLUTION_PROBE=0 — выключить.
PROBE = env("SOLUTION_PROBE", "1") != "0"
# Пробный вызов /rerank для PLATFORM PROBE: только локально (логов платформы нет — на ней он бесполезен).
PROBE_RERANK = env("SOLUTION_PROBE_RERANK", "") == "1"

# Доработки, ждущие замера на golden set (eval/experiments.md, «Отложенная валидация»). По умолчанию выключены:
# поведение строго как у v1.3.
FEWSHOT = env("SOLUTION_FEWSHOT", "fictional")         # 7.6 (принято): fictional — вымышленные примеры; demo — из демо-вопросов
FIX_DOCNUM = env("SOLUTION_FIX_DOCNUM", "") == "1"     # B3: номера документов не проверяются как числа
CHECK_REFS = env("SOLUTION_CHECK_REFS", "") == "1"     # 7.1: проверка номеров пунктов и документов в ответе
DATE_CONDITIONS = env("SOLUTION_DATE_CONDITIONS", "") == "1"   # R4: справка по датам с условиями и редакциями законов
CROSS_REFS = env("SOLUTION_CROSS_REFS", "") == "1"             # R6: фрагменты законов, на которые ссылаются найденные
ANSWER_TEMPLATE = env("SOLUTION_ANSWER_TEMPLATE", "1") != "0"  # B14 (принято): ответ «… Источник: …», после источника ничего
CHUNK_FIXES = env("SOLUTION_CHUNK_FIXES", "") == "1"           # B19–B20: заголовок статьи — к первому пункту; продолжения с вводной фразой
COMPANY_TOP = env("SOLUTION_COMPANY_TOP", "0") == "1"          # B22: выключен; 1 — документы компании по поиску, а не все
CHECK_FIXES = env("SOLUTION_CHECK_FIXES", "1") != "0"          # пакет 2 (принято): ложные срабатывания проверок, B1, синонимы, даты
SOURCE_RULE = env("SOLUTION_SOURCE_RULE", "1") != "0"          # B14b (принято): источник — где написано именно то, что в ответе
GENERAL_POINTS = env("SOLUTION_GENERAL_POINTS", "1") != "0"    # B12 (принято): общие пункты больших статей — вне урезанного бюджета
REWRITE = env("SOLUTION_REWRITE", "1") != "0"                  # R7 (принято): переформулирование запроса (диалог / слабый поиск)
REWRITE_PROMPT = env("SOLUTION_REWRITE_PROMPT", "1") != "0"     # R7b: 0 — переформулировка только для поиска, модели не показывается
REWRITE_COS = 0.58     # R7: поиск «слабый», если лучший косинус и по законам, и по документам компании ниже порога
REWRITE_BM25 = 10.0    # R7: то же без эмбеддингов — по лучшему BM25
CONCISE = env("SOLUTION_CONCISE", "1") != "0"            # B9 (принято): отвечать строго на вопрос, без лишних сведений
SOFT_DEGRADE = env("SOLUTION_SOFT_DEGRADE", "1") != "0"  # B5 (принято): разовый 4xx не понижает уровень на весь прогон
RERANK_RECHECK = env("SOLUTION_RERANK_RECHECK", "1") != "0"  # B6 (принято): реранкер отключается временно
LEVEL_FORECAST = env("SOLUTION_LEVEL_FORECAST", "1") != "0"  # B7 (принято): уровень по прогнозу оставшегося времени
FINAL_PASS = env("SOLUTION_FINAL_PASS", "1") != "0"          # B8 (принято): остаток времени — на переответ на уровне 4
PREBUILT_INDEX = env("SOLUTION_PREBUILT_INDEX", "1") != "0"  # 7.2 (принято): готовые эмбеддинги из index_vectors.json

# Текущая дата для промпта. SOLUTION_TODAY (ГГГГ-ММ-ДД) фиксирует её в тестах; на платформе не задаётся.
SOLUTION_TODAY = env("SOLUTION_TODAY")


def today() -> date:
    if SOLUTION_TODAY:
        try:
            return date.fromisoformat(SOLUTION_TODAY)
        except ValueError:
            pass
    return date.today()


def debug_dump(record: dict) -> None:
    if not DEBUG:
        return
    import json
    with DEBUG_LOCK, open("debug.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# Вне фасада сохраняем режим, заданный при запуске пакетного конвейера.
MODE = env("SOLUTION_MODE", "batch")
_WEB_DEADLINE: ContextVar[float | None] = ContextVar("web_deadline", default=None)


@contextmanager
def web_request(deadline: float = float("inf")):
    """Абсолютный monotonic-дедлайн. Прогрев не ограничен бюджетом пакетного запуска."""
    token = _WEB_DEADLINE.set(deadline)
    try:
        yield
    finally:
        _WEB_DEADLINE.reset(token)


def is_web() -> bool:
    return MODE == "web" or _WEB_DEADLINE.get() is not None


def remaining() -> float:
    """Остаток пакетного бюджета. Веб-запросы не участвуют в снижении уровня из-за дедлайна CSV."""
    return 3600.0 if is_web() else DEADLINE - time.monotonic()


def request_remaining() -> float:
    deadline = _WEB_DEADLINE.get()
    return float("inf") if deadline is None else deadline - time.monotonic()
