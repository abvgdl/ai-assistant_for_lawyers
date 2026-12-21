import importlib.util
import os
import shutil
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import harness


@unittest.skipIf(harness.target() == "baseline", "только для нового корпуса")
class IngestionTest(unittest.TestCase):
    def setUp(self):
        harness.load_core()
        from legal_assistant import Corpus
        self.load = Corpus
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir()
        self.db = self.root / "store.sqlite"

    def sync(self):
        return self.load(self.docs, database=self.db)

    def test_versions_reuse_dedup_and_delete(self):
        a = self.docs / "a.txt"
        b = self.docs / "b.md"
        a.write_text("Договор аренды", encoding="utf8")
        b.write_text("Лизинг оборудования", encoding="utf8")
        (self.docs / "copy.md").write_bytes(a.read_bytes())
        first = self.sync()
        self.assertEqual(first.stats["duplicates"], 1)
        self.assertEqual(first.get_document("a")["aliases"], ["copy.md"])
        (self.docs / "copy.md").unlink()
        with patch("kb.parse_document", side_effect=AssertionError):
            self.assertEqual(self.sync().stats["reused"], 2)
        a.write_text("Договор перевозки", encoding="utf8")
        second = self.sync()
        self.assertEqual((second.stats["indexed"], second.stats["reused"]), (1, 1))
        self.assertEqual(second.search("перевозки")[0]["version"], 2)
        self.assertFalse(second.search("аренды"))
        self.assertTrue(first.search("аренды"))
        b.unlink()
        third = self.sync()
        self.assertEqual(third.stats["deleted"], 1)
        self.assertFalse(third.search("лизинг"))
        a.write_text("Правка", encoding="utf8")
        (self.docs / "z.laws.jsonl").write_text("{", encoding="utf8")
        with self.assertRaises(ValueError):
            self.sync()
        with sqlite3.connect(self.db) as db:
            rows = db.execute("SELECT body FROM versions WHERE path='a.txt' ORDER BY version").fetchall()
            self.assertEqual(rows, [("Договор аренды",), ("Договор перевозки",)])

    def test_dense_incremental(self):
        from legal_assistant import ModelSettings, ModelClient
        a = self.docs / "a.txt"
        a.write_text("Аренда", encoding="utf8")
        (self.docs / "b.txt").write_text("Поставка", encoding="utf8")
        calls = []
        def embed(texts):
            calls.extend(texts)
            return [[1., 0.] for text in texts]
        def build(model):
            client = ModelClient(ModelSettings(base_url="https://provider.invalid", embed_model=model))
            self.addCleanup(client.close)
            with client.activate(), patch("index.embed", embed):
                index = self.sync().index
                index.build_dense()
                self.assertEqual(len(index.vecs), 2)
        build("a")
        build("a")
        self.assertEqual(len(calls), 2)
        a.write_text("Лизинг", encoding="utf8")
        build("a")
        self.assertEqual(len(calls), 3)
        build("b")
        self.assertEqual(len(calls), 5)

    def test_docx(self):
        path = self.docs / "test.docx"
        with zipfile.ZipFile(path, "w") as f:
            f.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                       '<w:p><w:r><w:t>Поставка мебели</w:t></w:r></w:p></w:document>')
        self.assertEqual(self.load(path).search("мебель")[0]["quote"], "Поставка мебели")

    @unittest.skipUnless(shutil.which("pdftotext") and (shutil.which("tesseract") or
                         (importlib.util.find_spec("tesserocr") and os.getenv("TESSDATA_PREFIX"))), "Poppler + OCR")
    def test_scan_and_text_same_file(self):
        path = self.docs / "mixed.pdf"
        shutil.copy(harness.FIXTURES / "mixed.pdf", path)
        first = self.sync()
        self.assertEqual(first.search("оборудование")[0]["pages"], [1])
        hit = first.search("гарантийный")[0]
        self.assertEqual(hit["pages"], [2])
        self.assertIn("24", hit["quote"])
        self.assertEqual([p[2] for p in first.get_document("mixed")["pages"]], ["text", "ocr"])
        with patch("legal_assistant.ingestion.read_pdf", side_effect=AssertionError):
            self.assertEqual(self.sync().stats["extracted"], 0)
        self.assertFalse(self.load(path, ocr="off").search("гарантийный"))

    def test_laws(self):
        from refs import mentions
        corpus = self.load(harness.DATA / "rf")
        self.assertGreaterEqual(len(corpus.kb.laws), 78)
        for d in corpus.kb.laws:
            self.assertTrue(d.article and d.act)
            self.assertTrue(corpus.metadata[d.idx]["source_url"].startswith("https://www.consultant.ru/"))
        self.assertTrue(all(0 <= c.start < c.end for c in corpus.kb.chunks))
        self.assertEqual(mentions(corpus.kb, "ст. 421 ГК РФ", "")[0][2].article, "421")
        self.assertEqual(corpus.search("свобода договора")[0]["article"], "421")

    def test_html_filter_and_article_validation(self):
        from tools.fetch_laws import parse
        html = ('<div class="document-page__title-link">Редакция 2026</div>'
                '<div class="document-page__content"><div class="document__style"><p>ГК РФ Статья 1. Тест</p></div>'
                '<div class="document__insert"><p>Примечание</p></div><p>1. Текст <a>статьи</a>.</p></div>')
        row = parse(html, "ГК РФ", "1", "Глава 1", "test")
        self.assertEqual(row["text"], "Статья 1. Тест\n1. Текст статьи.")
        with self.assertRaises(ValueError):
            parse(html, "ГК РФ", "2", "Глава 1", "test")

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "нужны web/requirements.txt")
    def test_search_api_without_provider(self):
        import subprocess
        import sys
        code = """
import time
from fastapi.testclient import TestClient
from web.server import app
with TestClient(app) as client:
    for _ in range(200):
        if client.get('/api/ready').status_code == 200:
            break
        time.sleep(0.05)
    response = client.get('/api/search', params={'q':'свобода договора','kind':'law','limit':1})
    assert response.status_code == 200, response.text
    hit, = response.json()
    assert hit['article'] == '421'
    doc = client.get('/api/documents/' + hit['doc_id']).json()
    assert doc['text'][hit['start']:hit['end']] == hit['quote']
    assert client.get('/api/search', params={'q':' ','limit':0}).status_code == 422
"""
        env = dict(os.environ, KB_SOURCE=str(harness.DATA / 'rf'), KB_DATABASE=str(self.db),
                   LLM_BASE_URL="", BASE_URL="", OPENAI_BASE_URL="", EMB_BASE_URL="", RERANK_BASE_URL="")
        subprocess.run([sys.executable, "-c", code], env=env, cwd=harness.ROOT, timeout=25, check=True)
