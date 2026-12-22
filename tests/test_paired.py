import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("numpy"), "NumPy is an experiment dependency")
class PairedTests(unittest.TestCase):
    def test_exact(self):
        from evaluation.paired import mcnemar, sign_test, holm
        self.assertEqual(mcnemar(0,0), 1)
        self.assertEqual(mcnemar(6,0), 1/32)
        self.assertEqual(mcnemar(1,7), 18/256)
        self.assertEqual(sign_test([2,2,2]), .25)
        self.assertEqual(sign_test([0,0]), 1)
        self.assertEqual(sign_test([1]*7+[-1]), mcnemar(7,1))
        self.assertEqual(holm([.03,.01,.02,1]), [.06,.04,.06,1])
        with self.assertRaises(ValueError):
            holm([float("nan")])

    def test_pairing(self):
        from evaluation.paired import Paired
        engine = Paired({"a":["x"],"b":["x","y"],"c":["y"],"d":["z"]}, draws=500)
        a = {q:{"m":0} for q in "abcd"}
        b = {q:{"m":int(q!="d")} for q in "dcba"}
        def compare(x,y):
            return next(engine.compare(x,y,["m"],{"m"}))
        r = compare(a,b)
        self.assertEqual((r["clusters"],r["wins"],r["delta"]), (2,3,.75))
        self.assertEqual((r["cluster_low"],r["cluster_high"]), (0,1))
        self.assertEqual(r["cluster_p"],1)
        self.assertEqual(compare(a,a)["low"],0)
        self.assertAlmostEqual(compare(b,a)["high"],-r["low"])
        with self.assertRaises(ValueError):
            compare(a,{})
        for bad in (.5, float("nan")):
            with self.assertRaises(ValueError):
                compare(a,dict(b,a={"m":bad}))

    def test_single_cluster(self):
        from evaluation.paired import Paired
        scores = {q:{"m":1} for q in "ab"}
        engine = Paired({q:["x"] for q in scores}, draws=10)
        r = next(engine.compare(scores,scores,["m"],{"m"}))
        self.assertIsNone(r["cluster_low"])
        self.assertIsNone(r["cluster_p"])
        self.assertTrue(r["constant"])
