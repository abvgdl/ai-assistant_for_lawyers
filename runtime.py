"""Состояние прогона: флаги деградации, скользящие средние времени, прогресс, выбор уровня обработки."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
import threading
import time

from config import LEVEL_FORECAST, MAX_WORKERS, remaining


class Flags:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.chat_fail_streak = 0      # подряд неудачных вызовов модели (после всех повторов)
        self.last_probe = 0.0
        self.rerank_fail = 0           # неустранимые ошибки реранкера (404, формат)
        self.rerank_streak = 0         # подряд любых неудач реранкера
        self.rerank_off = False
        self.rerank_logged = False
        self.dense = False
        self.compact = False           # прокси отклонил полный запрос — все вопросы в компактном режиме
        self.minimal = False           # прокси отклонил и компактный — минимальный режим
        self.tiny = False              # прокси отклонил и минимальный — запрос размером со стартовый пример
        self.soft4xx_streak = 0        # B5: вопросов подряд с повторным 4xx (не «слишком велик»)
        self.degraded_at = -1          # B5: номер завершённого вопроса, когда понизили режим (для повторной пробы)
        self.rerank_off_at = None      # B6: когда реранкер временно отключён (время, номер вопроса)
        self.rerank_off_q = 0
        self.rerank_off_permanent = False
        self.stats = {"llm_ok": 0, "fallback": 0, "repaired": 0, "trimmed": 0, "rerank_ok": 0,
                      "level4": 0, "level3": 0, "level2": 0, "level1": 0, "skipped": 0}

    def inc(self, k: str) -> None:
        with self.lock:
            self.stats[k] = self.stats.get(k, 0) + 1


class Timing:
    """Скользящее среднее длительности вызовов: по нему выбирается уровень обработки."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ema: dict[str, float] = {}

    def add(self, key: str, value: float) -> None:
        with self.lock:
            old = self.ema.get(key)
            self.ema[key] = value if old is None else 0.7 * old + 0.3 * value

    def get(self, key: str, default: float) -> float:
        with self.lock:
            return self.ema.get(key, default)

    def drop(self, key: str) -> None:
        with self.lock:
            self.ema.pop(key, None)


def llm_seems_down() -> bool:
    """Предохранитель: после 6 подряд неудачных вызовов не ждём модель, а раз в 20 с пробуем снова."""
    state = current()
    with state.flags.lock:
        if state.flags.chat_fail_streak < 6:
            return False
        now = time.monotonic()
        if now - state.flags.last_probe > 20:
            state.flags.last_probe = now
            return False
        return True


class Progress:
    def __init__(self) -> None:
        self.n = 1
        self.finished = 0
        self.lock = threading.Lock()


def per_question_budget() -> float:
    """Сколько секунд в среднем можно потратить на каждый оставшийся вопрос."""
    state = current()
    with state.progress.lock:
        left = max(1, state.progress.n - state.progress.finished)
    return max(0.0, remaining() - 15) * state.workers / left


def question_cost(level: int) -> float:
    """Ожидаемое время одного вопроса на уровне (с реранкером и исправлением): скользящее среднее фактических
    длительностей вопросов, пока его нет — оценка по времени вызова модели."""
    state = current()
    full = state.timing.get("chat_full", 8.0)
    comp = state.timing.get("chat_compact", full * 0.6)
    mini = state.timing.get("chat_min", comp * 0.7)
    rr = 0.0 if state.flags.rerank_off else state.timing.get("rerank", 2.0)
    default = {4: (full + rr) * 1.3, 3: full * 1.1, 2: comp * 1.05, 1: mini, 0: mini * 0.5}[level]
    return state.timing.get(f"q{level}", default)


def _choose_level_forecast() -> int:
    """B7: самый высокий уровень, при котором «оставшиеся вопросы × время вопроса / MAX_WORKERS» с запасом 20%
    укладывается в оставшееся время."""
    state = current()
    full = state.timing.get("chat_full", 8.0)
    comp = state.timing.get("chat_compact", full * 0.6)
    mini = state.timing.get("chat_min", comp * 0.7)
    rem = remaining() - 15
    if rem < min(mini, 15.0):
        return 0
    if state.flags.minimal:
        return 1
    with state.progress.lock:
        left = max(1, state.progress.n - state.progress.finished)
    allowed = (2, 1) if state.flags.compact else (4, 3, 2, 1)
    for lv in allowed:
        if left * question_cost(lv) / state.workers * 1.2 <= rem:
            return lv
    return allowed[-1]


def choose_level() -> int:
    """4 — реранкер + полный контекст + исправление чисел; 3 — полный контекст без реранкера;
    2 — компактный контекст; 1 — минимальный контекст; 0 — времени не осталось (запасной ответ)."""
    state = current()
    if LEVEL_FORECAST:
        return _choose_level_forecast()
    full = state.timing.get("chat_full", 8.0)
    comp = state.timing.get("chat_compact", full * 0.6)
    mini = state.timing.get("chat_min", comp * 0.7)
    if remaining() - 15 < min(mini, 15.0):
        return 0
    per_q = per_question_budget()
    if state.flags.minimal:
        return 1
    if state.flags.compact:
        return 2 if per_q >= comp * 1.15 else 1
    rr = 0.0 if state.flags.rerank_off else state.timing.get("rerank", 2.0)
    if per_q >= (full + rr) * 1.6:
        return 4
    if per_q >= full * 1.2:
        return 3
    if per_q >= comp * 1.15:
        return 2
    return 1


class CallStats:
    """Статистика вызовов прокси для RUN STATS: попытки по типам, статусы, задержки, usage. Только учёт —
    на логику ядра не влияет."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.kinds: dict[str, dict] = {}
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "with_usage": 0}
        self.usage_keys: set[str] = set()

    def attempt(self, kind: str, outcome: str, sec: float) -> None:
        with self.lock:
            k = self.kinds.setdefault(kind, {"attempts": 0, "outcomes": {}, "lat": []})
            k["attempts"] += 1
            k["outcomes"][outcome] = k["outcomes"].get(outcome, 0) + 1
            if outcome == "ok":
                k["lat"].append(sec)

    def add_usage(self, usage) -> None:
        if not isinstance(usage, dict):
            return
        with self.lock:
            self.usage_keys.update(usage.keys())
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                self.usage_keys.update(f"prompt_tokens_details.{x}" for x in details)
            self.usage["with_usage"] += 1
            self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            hit = usage.get("prompt_cache_hit_tokens")
            if hit is None and isinstance(details, dict):
                hit = details.get("cached_tokens")
            self.usage["cached_tokens"] += int(hit or 0)


@dataclass
class RunState:
    flags: Flags = field(default_factory=Flags)
    timing: Timing = field(default_factory=Timing)
    progress: Progress = field(default_factory=Progress)
    calls: CallStats = field(default_factory=CallStats)
    workers: int = MAX_WORKERS


# Эти имена остаются точками входа пакетного запуска и его тестового стенда.
_BATCH = RunState()
FLAGS, TIMING, PROG, CALLS = _BATCH.flags, _BATCH.timing, _BATCH.progress, _BATCH.calls
ACTIVE_STATE = ContextVar("run_state", default=_BATCH)


def current() -> RunState:
    return ACTIVE_STATE.get()
