"""Веб-режим фасада: изоляция от batch, дедлайн запроса, освобождение рабочих потоков."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

import harness


def run_py(code: str, env: dict, timeout: int = 120) -> str:
    out = subprocess.run([sys.executable, "-c", code], cwd=harness.ROOT, capture_output=True, text=True,
                         env=dict(os.environ, **env), timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return out.stdout.strip().splitlines()[-1]


@unittest.skipIf(harness.target() == "baseline", "фасада нет в v1.3")
class WebModeTest(unittest.TestCase):
    ENV = {**harness.TEST_ENV, "SOLUTION_PREBUILT_INDEX": "0", "SOLUTION_MODE": ""}

    def test_web_mode_is_local_after_batch_import(self) -> None:
        code = """
import config, time, os
from assistant import LegalAssistant
config.DEADLINE = time.monotonic() - 1
bot = LegalAssistant()
assert not config.is_web() and config.remaining() < 0
assert not os.getenv("SOLUTION_MODE")
with config.web_request():
    assert config.is_web() and config.remaining() > 3000
    try:
        with config.web_request(time.monotonic() + 10):
            assert 0 < config.request_remaining() <= 10
            raise ValueError()
    except ValueError:
        assert config.request_remaining() == float("inf")
print(bot.health()["mode"], config.MODE, config.remaining() < 0)
"""
        self.assertEqual(run_py(code, self.ENV), "web batch True")

    def test_chat_wait_respects_request_deadline(self) -> None:
        code = ("import time, config, runtime, llm\n"
                "runtime.FLAGS.chat_fail_streak = 10; runtime.FLAGS.last_probe = time.monotonic()\n"
                "t = time.monotonic()\n"
                "try:\n    with config.web_request(t + 8):\n        llm.chat([{'role': 'user', 'content': 'x'}])\nexcept llm.APIError:\n    pass\n"
                "print(round(time.monotonic() - t))")
        self.assertLessEqual(int(run_py(code, self.ENV)), 5)   # без дедлайна запроса ждал бы почти час

    def test_timed_out_answer_frees_worker(self) -> None:
        code = ("import time, runtime\n"
                "from assistant import LegalAssistant\n"
                "bot = LegalAssistant(answer_timeout=2)\n"
                "bot.warmup()\n"
                "futs = []\n"
                "orig = bot._pool.submit\n"
                "bot._pool.submit = lambda *a, **k: futs.append(orig(*a, **k)) or futs[-1]\n"
                "bot.client.state.flags.chat_fail_streak = 10; bot.client.state.flags.last_probe = time.monotonic()\n"
                "r = bot.answer_text('Какая арендная плата по договору с «Северным Складом»?')\n"
                "t = time.monotonic()\n"
                "futs[0].result(timeout=20)\n"
                "print(r.status, r.warnings[0]['code'] in ('timeout', 'llm_unavailable'), round(time.monotonic() - t) <= 6)")
        env = {**self.ENV, "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_API_KEY": "x", "LLM_MODEL": "m"}
        self.assertEqual(run_py(code, env, timeout=90), "error True True")   # без дедлайна поток висел бы почти час

    def test_expired_request_does_not_hold_gate_or_wait_for_cooldown(self) -> None:
        code = """
import config, llm, time
gate = llm.Gate(1)
gate.acquire()
llm.set_cooldown(60)
with config.web_request(time.monotonic() - 1):
    for operation in (gate.acquire, llm.wait_cooldown):
        try:
            operation()
        except llm.APIError:
            continue
        raise AssertionError("expired request accepted")
print(gate.active)
"""
        self.assertEqual(run_py(code, self.ENV, timeout=10), "1")

    def test_batch_has_no_request_deadline(self) -> None:
        code = "import config\nprint(config.request_remaining() == float('inf'))"
        self.assertEqual(run_py(code, self.ENV), "True")


if __name__ == "__main__":
    unittest.main()
