from collections import Counter
import tempfile
import unittest

import harness


@unittest.skipIf(harness.target() == "baseline", "requires the explicit corpus")
class StatuteTests(unittest.TestCase):
    def test_split_and_coordinates(self):
        harness.load_core()
        from experiments.retrieval.matrix import snapshot
        from experiments.reranking.statutes import statutes

        with tempfile.TemporaryDirectory() as tmp:
            _, docs, _, old = snapshot(tmp)
            datasets = statutes(docs)
        self.assertEqual([r["query_id"] for r in datasets["previous"]],
                         [r["query_id"] for r in old["test"]])
        for split, size in (("dev", 4), ("test", 8)):
            allowed = {e["doc_id"] for r in old[split] for e in r["gold_evidence"]}
            self.assertEqual(Counter(r["family"] for r in datasets[split]),
                             {"gk": size, "tk": size, "pd": size})
            for row in datasets[split]:
                articles = {e["doc_id"] for e in row["gold_evidence"]}
                self.assertEqual(len(articles), 2)
                self.assertTrue(articles <= allowed)
                for e in row["gold_evidence"]:
                    self.assertEqual(docs[e["doc_id"]][e["start"]:e["end"]], e["quote"])
