import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import harness


@unittest.skipIf(harness.target() == "baseline", "только для нового корпуса")
class ChunkTests(unittest.TestCase):
    def setUp(self):
        harness.load_core()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root/"cache.sqlite"
        self.path = self.root/"source.txt"
        self.path.write_text("Оплата поставки " * 25, encoding="utf8")

    def test_spans(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import TOKEN, split
        for mode in ("fixed", "sliding_window", "structural", "recursive", "semantic", "parent_child"):
            for text in ("", " ", "Я", "Ёж 🔍 café № 5. " * 50, "слово " * 500):
                doc = Doc(0, "d", "company", "Д", "Заголовок", text)
                config = ChunkingConfig(mode, 13, min_tokens=3, include_heading=True)
                with patch("legal_assistant.chunking.similarities", return_value=[]):
                    parts = split(doc, config)
                    self.assertEqual(parts, split(doc, config))
                self.assertEqual(len({c.chunk_id for c in parts}), len(parts))
                covered = set()
                for c in parts:
                    self.assertEqual(c.text, text[c.start:c.end])
                    self.assertLessEqual(c.token_count, 13)
                    self.assertEqual(c.token_count, len(TOKEN.findall(c.text)))
                    covered.update(range(c.start,c.end))
                self.assertTrue(all(i in covered for i,x in enumerate(text) if not x.isspace()))

    def test_structure(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import split
        doc = Doc(0, "d", "law", "Акт", "Закон", "Раздел I\nГлава 2\nСтатья 12.3. Сроки\n"
                  "1.2. Применяются правила ст. 5.\nа) кроме случаев отмены\n2) возврат")
        c = split(doc, ChunkingConfig("structural", include_heading=True))[-2]
        self.assertEqual((c.article,c.point,c.sub), ("12.3","1.2",True))
        self.assertIn("Глава 2", c.search)
        self.assertNotIn("Глава", c.text)
        self.assertIn("а)", c.text)

    def test_overlap(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import split
        doc = Doc(0,"x","company","",""," ".join(map(str,range(18))))
        a,b = split(doc,ChunkingConfig("sliding_window",10))
        self.assertEqual(doc.text[b.start:a.end], "8 9")
        for kwargs in (dict(overlap=1),dict(max_tokens=0),dict(strategy="unknown")):
            with self.assertRaises(ValueError):
                ChunkingConfig(**kwargs)

    def test_pdf_and_cache(self):
        from legal_assistant import ChunkingConfig, Corpus
        pdf = self.root/"pages.pdf"
        pdf.write_bytes(b"mock")
        with patch("legal_assistant.ingestion.read_pdf", return_value=(["Оплата товара","Срок поставки"],["text","ocr"])) as read:
            def load(n):
                return Corpus(pdf,database=self.db,chunking=ChunkingConfig("fixed",n))
            self.assertEqual(load(4).search("поставки")[0]["pages"],[1,2])
            hit = load(2).search("поставки")[0]
            self.assertEqual((hit["pages"],hit["version"]),([2],1))
            self.assertEqual(load(4).stats["reused"],1)
            read.assert_called_once()

    def test_parents(self):
        from legal_assistant import ChunkingConfig, Corpus
        corpus = Corpus(self.path,chunking=ChunkingConfig("parent_child",4,parent_tokens=12,context_tokens=15))
        hits = corpus.search("поставки")
        self.assertEqual(len(set(h["parent_id"] for h in hits)),2)
        self.assertEqual(sum(h["token_count"] for h in hits),15)
        self.assertEqual(len(corpus.search("поставки",expand=False)),5)
        for h in hits:
            self.assertEqual(h["quote"],corpus.get_document(h["doc_id"])["text"][h["start"]:h["end"]])

    def test_semantic_cache(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import split
        doc = Doc(0,"x","company","","","Оплата сегодня. Доставка завтра.")
        vectors = [Mock(),Mock()]
        vectors[0].tolist.return_value = [1.,0.]
        vectors[1].tolist.return_value = [0.,1.]
        with sqlite3.connect(self.db) as db, patch("legal_assistant.chunking.semantic.encoder") as encoder:
            encoder.return_value.encode.return_value = vectors
            for threshold, expected in ((.5,2),(-.5,1)):
                cfg = ChunkingConfig("semantic",10,min_tokens=2,threshold=threshold)
                self.assertEqual(len(split(doc,cfg,db)), expected)
            encoder.return_value.encode.assert_called_once()

    def test_metrics(self):
        from evaluation.metrics import evaluate
        r = evaluate([{1,2},{3}],[[1],[1,2],[2],[3,4]])
        self.assertEqual(r["recall@3"],.5)
        self.assertEqual(r["complete@3"],0)
        self.assertEqual(r["complete@5"],1)
        self.assertEqual(r["precision@5"],.75)
        self.assertEqual(r["mrr@5"],.5)
        self.assertEqual(evaluate([{512}],[list(range(513))])["budget512"],0)
        self.assertEqual(evaluate([{1}],[])["ndcg@5"],0)

    def test_dataset(self):
        from evaluation.metrics import validate
        from legal_assistant import Corpus
        self.path.unlink()
        for folder in ("data/rf","examples/procurement"):
            shutil.copytree(folder,self.root/Path(folder).name)
        corpus = Corpus(self.root)
        splits = {k:[json.loads(x) for x in Path(f"evaluation/datasets/chunking_{k}.jsonl").read_text().splitlines()]
                  for k in ("dev","test")}
        validate(splits,{corpus.ids[d.idx]:d.text for d in corpus.kb.docs})

    def test_parent_child_overlap(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import split
        doc = Doc(0, "d", "company", "", "", " ".join(map(str, range(40))))
        parts = split(doc, ChunkingConfig("parent_child", 10, child_overlap=.2, parent_tokens=18))
        self.assertEqual([c.text.split()[0] for c in parts], ["0", "8", "18", "26", "36"])
        self.assertEqual(len({c.parent_id for c in parts}), 3)
        for c in parts:
            self.assertTrue(c.parent_start <= c.start < c.end <= c.parent_end)
        with self.assertRaises(ValueError):
            ChunkingConfig("parent_child", child_overlap=1)

    def test_structural_parents(self):
        from kb import Doc
        from legal_assistant import ChunkingConfig
        from legal_assistant.chunking import TOKEN, split
        text = ("Источник: Акт\nСтатья 1.1. Условия\n1. Поставка товара\nа) по заявке\n"
                "2. " + "оплата " * 30 + "\nСтатья 2. Сроки\n1. День\n2. Месяц")
        doc = Doc(0, "d", "law", "Акт", "Закон", text)
        for unit, count in (("article", 2), ("clause", 4), ("adaptive", 3)):
            cfg = ChunkingConfig("parent_child", 10, parent_unit=unit, child_strategy="structural",
                                 child_overlap=.2, short_article_tokens=20)
            chunks = split(doc, cfg)
            self.assertEqual(len({c.parent_id for c in chunks}), count)
            covered = set()
            for c in chunks:
                self.assertTrue(c.parent_start <= c.start < c.end <= c.parent_end)
                self.assertLessEqual(c.token_count, 10)
                covered.update(m.start() for m in TOKEN.finditer(text, c.start, c.end))
            self.assertEqual(covered, {m.start() for m in TOKEN.finditer(text)})
            item = next(c for c in chunks if "заявке" in c.text)
            self.assertIn("Поставка", text[item.parent_start:item.parent_end])
