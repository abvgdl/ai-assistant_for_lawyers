"""HTTP-клиент к OpenAI-совместимому прокси: повторы, общий cooldown при 429, адаптивная параллельность;
вызовы chat, embeddings, rerank."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import random
import threading
import time

import httpx

import runtime
from config import MODELS, ModelSettings, RERANK_RECHECK, log, remaining, request_remaining
from runtime import llm_seems_down
from textproc import THINK_RE


class APIError(Exception):
    def __init__(self, msg: str, transient: bool = False, status: int | None = None, detail: str = "") -> None:
        super().__init__(msg)
        self.transient = transient
        self.status = status      # HTTP-код ответа прокси, если был
        self.detail = detail      # начало текста ошибки прокси (для отличия «запрос слишком велик» от прочих 4xx)


RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}


class Gate:
    """Адаптивное ограничение одновременных запросов: при 429 снижаем, после серии успехов повышаем."""

    def __init__(self, limit: int) -> None:
        self.max = max(1, limit)
        self.limit = self.max
        self.active = 0
        self.ok = 0
        self.cv = threading.Condition()

    def acquire(self) -> None:
        with self.cv:
            while self.active >= self.limit and remaining() > 8:
                budget = request_remaining()
                if budget <= 0:
                    raise APIError("истекло время ожидания очереди", transient=True)
                self.cv.wait(timeout=min(0.5, budget))
            self.active += 1

    def release(self, status: int) -> None:
        with self.cv:
            self.active -= 1
            if status == 429:
                if self.limit > 1:
                    self.limit -= 1
                    log(f"Прокси ограничивает частоту — одновременных запросов теперь {self.limit}")
                self.ok = 0
            elif 200 <= status < 300:
                self.ok += 1
                if self.ok >= 10 and self.limit < self.max:
                    self.limit += 1
                    self.ok = 0
            self.cv.notify_all()


class ModelClient:
    """Один провайдер, его соединения, лимит параллельности и статистика."""

    def __init__(self, settings: ModelSettings, *, transport: httpx.BaseTransport | None = None,
                 pooled: bool = True):
        self.settings = settings
        self.state = runtime.RunState(workers=settings.workers)
        self.gate = Gate(settings.workers)
        self.cool_lock = threading.Lock()
        self.cool_until = 0.0
        self.http = httpx.Client(transport=transport) if pooled and settings.base_url else None

    @contextmanager
    def activate(self):
        client_token = _ACTIVE.set(self)
        state_token = runtime.ACTIVE_STATE.set(self.state)
        try:
            yield self
        finally:
            runtime.ACTIVE_STATE.reset(state_token)
            _ACTIVE.reset(client_token)

    def close(self) -> None:
        if self.http is not None:
            self.http.close()


_ACTIVE: ContextVar[ModelClient | None] = ContextVar("model_client", default=None)
_BATCH_CLIENT = ModelClient(MODELS, pooled=False)


def model_settings() -> ModelSettings:
    client = _ACTIVE.get()
    return client.settings if client is not None else MODELS


def set_cooldown(sec: float) -> None:
    """При 429 все потоки делают общую паузу, а не долбят прокси каждый сам по себе."""
    client = _ACTIVE.get() or _BATCH_CLIENT
    with client.cool_lock:
        client.cool_until = max(client.cool_until, time.monotonic() + sec)


def wait_cooldown() -> None:
    client = _ACTIVE.get() or _BATCH_CLIENT
    while True:
        with client.cool_lock:
            d = client.cool_until - time.monotonic()
        if d <= 0 or remaining() < 8:
            return
        budget = request_remaining()
        if d > budget:
            raise APIError("пауза прокси превышает время запроса", transient=True)
        time.sleep(min(d, 5.0))


def post_json(path: str, key: str, payload: dict, timeout: float = 90.0, attempts: int = 3,
              max_wait: float = 60.0) -> dict:
    """Запрос к прокси. Сетевые ошибки и 5xx — до `attempts` попыток с паузой; 429 — общая пауза и
    повтор, пока суммарное ожидание не превысит `max_wait`."""
    state = runtime.current()
    client = _ACTIVE.get() or _BATCH_CLIENT
    base_url = model_settings().base_url
    if not base_url or not key:
        raise APIError("нет LLM_BASE_URL или ключа")
    start = time.monotonic()
    fails = 0
    last = "?"
    while True:
        wait_cooldown()
        t = min(timeout, remaining() - 3, request_remaining() - 1)
        if t < 3:
            raise APIError(f"не осталось времени ({last})", transient=True)
        client.gate.acquire()
        status = -1
        t_req = time.monotonic()
        try:
            # За время ожидания свободного слота бюджет мог закончиться.
            t = min(t, request_remaining() - 1)
            if t < 3:
                raise APIError("не осталось времени после очереди", transient=True)
            headers = {"Authorization": "Bearer " + key}
            limits = httpx.Timeout(t, connect=min(15.0, t))
            if client.http is None:
                with httpx.Client(timeout=limits) as http:
                    r = http.post(base_url + path, headers=headers, json=payload)
            else:
                r = client.http.post(base_url + path, headers=headers, json=payload, timeout=limits)
            status = r.status_code
        except httpx.TransportError as exc:
            last = type(exc).__name__
            r = None
        finally:
            client.gate.release(status)
        kind = path.strip("/").split("/")[-1]
        sec = time.monotonic() - t_req
        if r is None:
            state.calls.attempt(kind, "timeout" if "Timeout" in last else "transport", sec)
        elif status >= 300:
            state.calls.attempt(kind, "http_429" if status == 429 else ("http_5xx" if status >= 500 else
                                                                          f"http_{status}"), sec)
        if r is not None:
            if status < 300:
                try:
                    data = r.json()
                except ValueError:
                    last = "bad json"
                    state.calls.attempt(kind, "bad_json", sec)
                else:
                    state.calls.attempt(kind, "ok", sec)
                    if isinstance(data, dict):
                        state.calls.add_usage(data.get("usage"))
                    return data
            elif status == 429:
                last = "HTTP 429"
                ra = r.headers.get("retry-after", "")
                delay = float(ra) if ra.replace(".", "", 1).isdigit() else 1.0 + random.random()
                set_cooldown(min(delay, 10.0))
                if time.monotonic() - start > max_wait:
                    raise APIError(f"HTTP 429 {path}", transient=True)
                continue
            elif status in RETRY_STATUS:
                last = f"HTTP {status}"
            else:
                raise APIError(f"HTTP {status} {path}", transient=False, status=status, detail=r.text[:300])
        fails += 1
        if fails >= attempts or time.monotonic() - start > max_wait + timeout:
            raise APIError(f"{last} {path}", transient=True)
        time.sleep(min(2 ** (fails - 1) + random.random(), 10.0, max(0.0, remaining() - 5),
                       max(0.0, request_remaining() - 1)))


def chat(messages: list[dict], max_tokens: int | None = None, timeout: float = 90.0) -> str:
    # Если модель несколько раз подряд не ответила, не бросаем вопрос, а ждём: раз в 20 с один поток
    # проверяет модель, остальные ждут его результата. Сдаёмся только у самого дедлайна.
    state = runtime.current()
    while llm_seems_down():
        if remaining() < 30 or request_remaining() < 5:
            raise APIError("модель недоступна до конца отведённого времени", transient=True)
        time.sleep(2.0)
    try:
        out = _chat(messages, model_settings().max_tokens if max_tokens is None else max_tokens, timeout)
    except APIError as exc:
        if exc.transient:
            with state.flags.lock:
                state.flags.chat_fail_streak += 1
        raise
    with state.flags.lock:
        state.flags.chat_fail_streak = 0
    return out


def _chat(messages: list[dict], max_tokens: int, timeout: float) -> str:
    settings = model_settings()
    tokens = max_tokens
    for step in range(2):
        try:
            data = post_json("/chat/completions", settings.api_key, {
                "model": settings.model, "messages": messages, "temperature": settings.temperature, "max_tokens": tokens,
            }, timeout=timeout, attempts=4)
        except APIError:
            if step == 0:
                raise
            break  # увеличенный лимит прокси не принял — считаем ответ пустым
        try:
            choice = data["choices"][0]
            content = choice.get("message", {}).get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise APIError("неожиданный формат ответа chat", transient=True)
        if isinstance(content, list):  # на случай ответа частями
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = THINK_RE.sub("", content).strip()
        if content:
            if choice.get("finish_reason") == "length":  # ответ упёрся в лимит токенов
                cut = max(content.rfind(". "), content.rfind(".\n"))
                if cut > len(content) // 3:
                    content = content[: cut + 1]
            return content
        if choice.get("finish_reason") == "length" and tokens < 4096 and step == 0:
            tokens = min(4096, tokens * 2)
            continue
        break
    raise APIError("пустой ответ модели", transient=True)


def embed(texts: list[str]) -> list[list[float]]:
    settings = model_settings()
    data = post_json("/embeddings", settings.embed_key, {"model": settings.embed_model, "input": texts, "encoding_format": "float"},
                     timeout=20, attempts=2, max_wait=30)
    items = data.get("data")
    if not isinstance(items, list) or len(items) != len(texts):
        raise APIError("неожиданный формат embeddings")
    out: list[list[float] | None] = [None] * len(texts)
    try:   # кривой ответ (нет поля, не числа, индекс вне диапазона) — как недоступные эмбеддинги: откат на BM25
        for pos, it in enumerate(items):
            i = int(it.get("index", pos))
            v = [float(x) for x in it["embedding"]]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out[i] = [x / n for x in v]
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise APIError(f"неожиданный формат embeddings: {type(exc).__name__}") from exc
    if any(v is None for v in out):
        raise APIError("получены не все embeddings")
    return out  # type: ignore[return-value]


def _rerank_disable(permanent: bool, why: str) -> None:
    """B6: отключить реранкер — навсегда (404, неверный формат) или временно (медленный, сбои подряд). Под FLAGS.lock."""
    state = runtime.current()
    f = state.flags
    f.rerank_off = True
    if permanent:
        f.rerank_off_permanent = True
        f.rerank_off_at = None
    else:
        f.rerank_off_at = time.monotonic()
        with state.progress.lock:
            f.rerank_off_q = state.progress.finished
    f.stats["rerank_disabled"] = f.stats.get("rerank_disabled", 0) + 1
    log(f"Реранкер отключён {'навсегда' if permanent else 'временно'}: {why}")


def _rerank_recheck() -> None:
    """B6: временно отключённый реранкер снова пробуем через 120 с или через 10 вопросов."""
    state = runtime.current()
    f = state.flags
    with f.lock:
        if not f.rerank_off or f.rerank_off_permanent or f.rerank_off_at is None:
            return
        with state.progress.lock:
            done = state.progress.finished
        if time.monotonic() - f.rerank_off_at < 120 and done - f.rerank_off_q < 10:
            return
        f.rerank_off = False
        f.rerank_off_at = None
        f.rerank_streak = 0
        f.stats["rerank_recheck"] = f.stats.get("rerank_recheck", 0) + 1
    state.timing.drop("rerank")
    log("Реранкер: повторная проба")


def rerank(query: str, docs: list[str], top_n: int) -> list[tuple[int, float]] | None:
    state = runtime.current()
    settings = model_settings()
    if RERANK_RECHECK:
        _rerank_recheck()
    if not settings.rerank_model or state.flags.rerank_off or not docs:
        return None
    t0 = time.monotonic()
    try:
        data = post_json("/rerank", settings.rerank_key, {"model": settings.rerank_model, "query": query, "documents": docs,
                                                 "top_n": min(top_n, len(docs))}, timeout=12, attempts=2,
                         max_wait=15)
        items = data.get("results") or data.get("data") or []
        res = []
        for pos, it in enumerate(items):
            i = int(it.get("index", pos))
            sc = it.get("relevance_score", it.get("score", 0.0))
            if 0 <= i < len(docs):
                res.append((i, float(sc or 0.0)))
        if not res:
            raise APIError("пустой ответ rerank")
        state.timing.add("rerank", time.monotonic() - t0)
        with state.flags.lock:
            state.flags.rerank_streak = 0
        if not state.flags.rerank_logged:
            state.flags.rerank_logged = True
            log(f"Реранкер работает, поля ответа: {sorted(data.keys())}, {time.monotonic() - t0:.1f} c")
        if state.timing.get("rerank", 0.0) > 6.0:
            if RERANK_RECHECK:
                with state.flags.lock:
                    _rerank_disable(False, "слишком медленный")
            else:
                state.flags.rerank_off = True
                log("Реранкер отключён: слишком медленный")
        state.flags.inc("rerank_ok")
        return res
    except (APIError, ValueError, TypeError, KeyError, AttributeError) as exc:
        with state.flags.lock:
            state.flags.rerank_streak += 1
            if not (isinstance(exc, APIError) and exc.transient):
                state.flags.rerank_fail += 1
            if RERANK_RECHECK:
                # B6: один тайм-аут не отключает; 2 сбоя подряд — временно; 2 неустранимые ошибки — навсегда
                if state.flags.rerank_fail >= 2:
                    _rerank_disable(True, "неустранимые ошибки")
                elif state.flags.rerank_streak >= 2:
                    _rerank_disable(False, "сбои подряд")
            else:
                slow = "Timeout" in str(exc)  # медленный реранкер нам не нужен — отключаем сразу
                if slow or state.flags.rerank_streak >= 3 or state.flags.rerank_fail >= 2:
                    state.flags.rerank_off = True
        log(f"Реранкер: ошибка ({exc}){'; отключён' if state.flags.rerank_off else ''}")
        return None
