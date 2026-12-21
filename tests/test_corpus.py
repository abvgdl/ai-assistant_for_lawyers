"""Проверки локального поиска без внешних моделей."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import harness


@unittest.skipIf(harness.target() == "baseline", "локальный корпус появился после v1.3")
class CorpusTest(unittest.TestCase):
    def setUp(self):
        harness.load_core()
        from corpus import Corpus
        self.load = Corpus
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir()
        self.doc = self.docs / "правила.md"
        self.doc.write_text("РЕГЛАМЕНТ\n1. Доступ\n1.1. Пропуск выдаёт секретарь.", encoding="utf-8")

    def test_archive_and_directory_match(self):
        archive = self.root / "docs.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(self.doc, self.doc.name)
        with patch("index.embed", side_effect=AssertionError("unexpected API call")):
            a, b = self.load(self.docs), self.load(archive)
            hits = a.search("пропуск", kind="company", limit=1)
            self.assertEqual(hits, b.search("пропуск"))
            self.assertEqual(len(hits), 1)
            hit = hits[0]
            text = b.get_document(hit["doc_id"])["text"]
            self.assertEqual(text[hit["start"]:hit["end"]], hit["quote"])
            self.assertIn("секретарь", hit["quote"])
            self.assertEqual(a.search("пропуск", kind="law"), [])
            self.assertEqual(a.search("автомобиль"), [])
            self.assertIsNone(a.get_document("unknown"))

    def test_invalid_source_never_loads_demo(self):
        self.doc.unlink()
        for source in [self.docs, self.root / "missing"]:
            with self.assertRaises(ValueError):
                self.load(source)

    def test_validate_search(self):
        corpus = self.load(self.docs)
        for args in [(" ",), ("a", 0), ("a", 21), ("a", True), ("a", 5, "unknown")]:
            with self.assertRaises(ValueError):
                corpus.search(*args)

    def test_facade_keeps_sources_separate(self):
        from assistant import LegalAssistant
        with patch.dict("os.environ", {"LLM_BASE_URL": "", "BASE_URL": "", "OPENAI_BASE_URL": ""}):
            a = LegalAssistant(source=self.docs)
            b = LegalAssistant(source=self.root / "missing")
            self.addCleanup(a.close)
            self.addCleanup(b.close)
            self.assertEqual(a.warmup()["documents"], 1)
            self.assertFalse(b.warmup()["kb_loaded"])
            self.assertEqual(b.list_documents(), [])
            self.assertEqual(len(a.list_documents()), 1)

    def test_custom_references_require_unique_document_number(self):
        from refs import mentions
        self.doc.write_text("ДОГОВОР № РТ-43/2030\n1.1. Оплата.", encoding="utf-8")
        corpus = self.load(self.docs)
        answer = "Источник — договор № РТ-43/2030, п. 1.1."
        self.assertEqual([d.path for _, _, d in mentions(corpus.kb, answer, "")], [self.doc.name])
        self.assertEqual(mentions(corpus.kb, "Договор № РТ-43/2031", ""), [])
        (self.docs / "другая-редакция.md").write_text("ДОГОВОР № РТ-43/2030\n1.1. Рассрочка.", encoding="utf-8")
        self.assertEqual(mentions(self.load(self.docs).kb, answer, ""), [])

    def test_demo_aliases_do_not_apply_to_custom_source(self):
        from refs import mentions
        self.doc.rename(self.docs / "А-08-2024.md")
        self.assertEqual(mentions(self.load(self.docs).kb, "Северный Склад", ""), [])

    def test_example_citations_resolve_across_documents(self):
        from result import extract_citations
        corpus = self.load(harness.ROOT / "examples" / "procurement")
        answer = ("Договор № СТ-41/2026, п. 2.2. Соглашение № ДС-12/2026, п. 1.1. "
                  "Регламент № РП-09/2026, п. 1.2.")
        refs = extract_citations(corpus.kb, answer, "", corpus.ids)
        quotes = {r["doc_id"]: r["quote"] for r in refs if r["clause"] and r["found"]}
        self.assertIn("240 000", quotes["supply"])
        self.assertIn("10 календарных", quotes["amendment"])
        self.assertIn("финансовый директор", quotes["approval"])
