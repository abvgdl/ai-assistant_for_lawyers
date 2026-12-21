import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import harness


@unittest.skipIf(harness.target()=="baseline","3.3")
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        harness.load_core()
        from legal_assistant import Corpus, ChunkingConfig, RetrievalConfig
        self.cfg, self.load = RetrievalConfig, Corpus
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"doc.txt"
        self.file.write_text("Первый договор поставки. Второй договор аренды. Третий договор обмена.")
        self.chunking = ChunkingConfig("parent_child",2,parent_tokens=4)

    def test_fusion(self):
        from legal_assistant.retrievers import combine
        cfg = self.cfg(mode="hybrid")
        self.assertEqual(combine([],[],cfg),[])
        ranked = combine([(1,1),(0,.1)],[(0,1),(1,.1)],cfg)
        self.assertEqual([i for i,_ in ranked],[0,1])
        self.assertAlmostEqual(ranked[0][1],1/61+1/62)
        cfg = self.cfg(fusion="weighted",dense_weight=.25)
        self.assertEqual(combine([(2,2),(1,2)],[(0,-1)],cfg),[(1,.75),(2,.75),(0,.25)])

    def test_explicit_fallback(self):
        for fallback in (False,True):
            corpus = self.load(self.file,retrieval=self.cfg(mode="dense",fallback=fallback))
            with patch.object(corpus.retriever,"prepare",side_effect=ImportError("model")):
                if not fallback:
                    with self.assertRaises(RuntimeError):
                        corpus.search("аренды")
                else:
                    hit = corpus.search("аренды")[0]
                    self.assertEqual(hit["actual_mode"],"bm25")
                    self.assertNotIn("dense",hit)

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy")
    def test_parent_fusion_and_citations(self):
        from legal_assistant.retrievers.encoding import Exact
        index = Exact([[1,0],[0,2],[0,1]])
        self.assertEqual(index.search([0,3],3,None),[(1,1.),(2,1.),(0,0.)])
        corpus = self.load(self.file,chunking=self.chunking,retrieval=self.cfg(mode="hybrid"))
        encoder = Mock()
        encoder.encode.side_effect = lambda texts,role: [[1,0] for _ in texts]
        corpus.retriever.encoder = encoder
        hits = corpus.search("аренды")
        self.assertEqual(len(hits),len(set(h["parent_id"] for h in hits)))
        self.assertEqual(len(hits),3)
        for hit in hits:
            self.assertIn("rrf_score",hit)
            self.assertIn("dense_rank",hit)
            self.assertEqual(hit["quote"],self.file.read_text()[hit["start"]:hit["end"]])
        self.assertEqual(corpus.search("аренды",kind="law"),[])

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy")
    def test_window_cache(self):
        from legal_assistant.retrievers.encoding import Encoder
        db = self.file.with_suffix(".sqlite")
        model = Mock(max_seq_length=6)
        tok = model.tokenizer
        tok.model_max_length = 10
        tok.num_special_tokens_to_add.return_value = 2
        tok.encode.side_effect = lambda t,**kw: [9] if t.endswith(": ") else list(range(len(t)))
        tok.build_inputs_with_special_tokens.side_effect = lambda ids:[10]+ids+[11]
        with patch.object(Encoder,"forward",side_effect=lambda batch:[[1,0] if ids[2]==0 else [0,1] for ids in batch]):
            engine = Encoder(self.cfg(),db,model)
            v = engine.encode(["abcd"],"passage")[0]
            self.assertAlmostEqual(float(v[0]/v[1]),3.,places=5)
            self.assertEqual(engine.windows["abcd"],2)
            engine.encode(["abcd"],"passage")
            self.assertEqual(engine.misses,2)
            engine.encode(["abcd"],"query")
            engine.encode(["abc"],"passage")
            self.assertEqual(engine.misses,5)
            other = Encoder(self.cfg(revision="other"),db,model)
            other.encode(["abcd"],"passage")
            self.assertEqual(other.misses,2)
