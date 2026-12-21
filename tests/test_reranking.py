import unittest
import re
from unittest.mock import patch

from experiments.reranking.cases import build
from experiments.reranking.run import reorder


class RerankingTests(unittest.TestCase):
    @patch("experiments.reranking.run.DEPTH", 10)
    def test_candidate_set_and_tail(self):
        pool = [(i, 20-i) for i in range(15)]
        for blend in (False, True):
            result = reorder(pool, list(range(10)), blend)
            self.assertCountEqual(result[:10], pool[:10])
            self.assertEqual(result[10:], pool[10:])
            self.assertEqual(reorder(pool, [0]*10, blend), pool)
        self.assertEqual(reorder(pool, list(range(10)))[:10], pool[:10][::-1])
        self.assertEqual(reorder(pool[:2], [0, 1], True), pool[:2])
        self.assertEqual(reorder([], []), [])

    def test_invalid_scores(self):
        for scores in ([], [float("nan")], [float("inf")], [1, 2]):
            with self.assertRaises(ValueError):
                reorder([(0, .5)], scores)

    def test_source_spans_and_split(self):
        docs, splits = build()
        self.assertEqual((len(docs), len(splits["dev"]), len(splits["test"])), (32, 18, 30))
        self.assertFalse({x["family"] for x in splits["dev"]} & {x["family"] for x in splits["test"]})
        for name, body in docs.items():
            if name.startswith("case"):
                self.assertGreater(len(re.findall(r"\w+|[^\w\s]", body)), 1024)
        for row in splits["dev"] + splits["test"]:
            evidence = row["gold_evidence"]
            self.assertEqual(len({e["doc_id"] for e in evidence}), 1 if row["kind"] == "single" else 2)
            for e in evidence:
                self.assertEqual(docs[e["doc_id"]][e["start"]:e["end"]], e["quote"])
