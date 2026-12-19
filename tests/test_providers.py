"""Проверка изоляции провайдеров без сети."""

import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
import harness


@unittest.skipIf(harness.target() == "baseline", "фасада нет в v1.3")
class ProvidersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness.load_core()

    def test_overrides_are_local_and_secrets_not_inherited(self):
        from legal_assistant import LegalAssistant, ModelSettings
        env = {"LLM_BASE_URL": "https://original.invalid", "LLM_API_KEY": "old-secret",
               "EMBEDDER_API_KEY": "old-emb", "RERANKER_API_KEY": "old-rr"}
        with patch.dict(os.environ, env):
            settings = ModelSettings.from_env({"BASE_URL": "https://other.invalid"})
            self.assertEqual((settings.api_key, settings.embed_key, settings.rerank_key), ("", "", ""))
            before = dict(os.environ)
            with LegalAssistant({"LLM_BASE_URL": "https://other.invalid", "LLM_API_KEY": "new-secret",
                                 "LLM_MODEL": "new-model", "TEMPERATURE": 0}) as bot:
                self.assertEqual(bot.health()["model"], "new-model")
                self.assertEqual(bot.health()["late_overrides_ignored"], [])
                self.assertEqual(bot.client.settings.embed_key, "new-secret")
                self.assertEqual(bot.client.settings.temperature, 0)
                self.assertNotIn("secret", repr(bot.client.settings) + repr(bot.health()))
                self.assertEqual(before, dict(os.environ))
            self.assertTrue(bot.client.http.is_closed)

    def test_concurrent_warmup_and_inference(self):
        from legal_assistant import LegalAssistant, ModelClient, ModelSettings
        import llm
        import runtime

        barrier = threading.Barrier(2, timeout=10)
        seen = {"a": [], "b": []}

        def make_bot(name):
            def respond(request):
                data = json.loads(request.content)
                endpoint = request.url.path.split("/")[-1]
                seen[name].append((request.url.host, endpoint, request.headers["authorization"], data["model"]))
                if endpoint == "embeddings":
                    return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]} for _ in data["input"]]})
                if endpoint == "rerank":
                    return httpx.Response(200, json={"results": [{"index": 0, "score": 1.0}]})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Ответ " + name}}]})

            settings = ModelSettings(base_url=f"https://{name}.invalid/v1/", api_key=name, model=name,
                                     embed_model="embed-" + name, rerank_model="rank-" + name)
            client = ModelClient(settings, transport=httpx.MockTransport(respond))
            self.addCleanup(client.close)
            bot = LegalAssistant(client=client, source=harness.ROOT / "examples" / "procurement")
            self.addCleanup(bot.close)
            return bot

        def run(bot):
            self.assertTrue(bot.warmup()["dense_index"])
            with bot.client.activate():
                barrier.wait()
                self.assertIs(runtime.current(), bot.client.state)
                self.assertEqual(llm.rerank("q", ["d"], 1), [(0, 1.0)])
            self.assertIs(runtime.current().flags, runtime.FLAGS)
            return bot.answer_text("Какой срок оплаты партии светильников?").text

        a, b = make_bot("a"), make_bot("b")
        with ThreadPoolExecutor(max_workers=2) as pool:
            answers = list(pool.map(run, [a, b]))
        for name, answer in zip("ab", answers):
            self.assertIn("Ответ " + name, answer)
            self.assertEqual(set(seen[name]), {
                (name + ".invalid", endpoint, "Bearer " + name, prefix + name)
                for endpoint, prefix in [("embeddings", "embed-"), ("rerank", "rank-"), ("completions", "")]
            })
        with a.client.activate():
            llm.set_cooldown(30)
            runtime.current().flags.rerank_off = True
        self.assertEqual(b.client.cool_until, 0)
        self.assertTrue(b.health()["rerank_enabled"])
        self.assertIsNot(a.client.state.calls, b.client.state.calls)
