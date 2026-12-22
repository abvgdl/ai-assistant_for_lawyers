"""Paired inference on fixed, aligned query sets. No model dependencies."""
from collections import Counter
from math import comb

import numpy as np


def components(sources):
    """Queries connected by direct or transitive shared evidence."""
    parent = {q:q for q in sources}

    def root(q):
        while q != parent[q]:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    owner = {}
    for q, docs in sources.items():
        if not docs:
            raise ValueError(f"No source for {q}")
        for doc in docs:
            parent[root(q)] = root(owner.setdefault(doc, q))
    return [root(q) for q in sources]


def mcnemar(wins, losses):
    n = wins + losses
    if min(wins, losses) < 0:
        raise ValueError("Negative counts")
    return min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def sign_test(sums):
    """Exact two-sided randomization under exchangeable signs of cluster totals."""
    counts = Counter({0: 1})
    for x in sums:
        if x != int(x):
            raise ValueError("Expected integer totals")
        if x:
            nxt = Counter()
            for s, n in counts.items():
                nxt[s+int(x)] += n
                nxt[s-int(x)] += n
            counts = nxt
    cutoff = abs(sum(sums))
    return sum(n for s,n in counts.items() if abs(s) >= cutoff) / sum(counts.values())


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-value")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p),0,-1)))
    return adjusted.tolist()


class Paired:
    def __init__(self, sources, draws=10000, seed=35):
        if len(sources) < 2 or draws < 2:
            raise ValueError("Insufficient data")
        self.ids = list(sources)
        self.draws, self.seed = draws, seed
        rng = np.random.default_rng(seed)
        labels, idx = np.unique(components(sources), return_inverse=True)
        n, g = len(self.ids), len(labels)
        self.groups = np.eye(g)[idx].T
        self.query = rng.multinomial(n, np.full(n, 1/n), size=draws) / n
        counts = rng.multinomial(g, np.full(g, 1/g), size=draws)
        weights = counts @ self.groups
        self.cluster = weights / weights.sum(axis=1, keepdims=True)

    def compare(self, baseline, candidate, metrics, binary):
        if set(self.ids) != set(baseline) or set(self.ids) != set(candidate):
            raise ValueError("Unpaired query IDs")
        def matrix(rows):
            values = np.array([[rows[q][m] for m in metrics] for q in self.ids], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite observation")
            return values

        a, b = matrix(baseline), matrix(candidate)
        delta = b - a
        def bounds(weights):
            return np.quantile(weights @ delta, [.025, .975], axis=0).T
        ci, cc = bounds(self.query), bounds(self.cluster)
        g = len(self.groups)
        for i, metric in enumerate(metrics):
            d = delta[:,i]
            wins, losses = int(sum(d>0)), int(sum(d<0))
            record = dict(metric=metric, n=len(d), clusters=g, baseline=float(a[:,i].mean()),
                          candidate=float(b[:,i].mean()), delta=float(d.mean()),
                          low=float(ci[i,0]), high=float(ci[i,1]),
                          cluster_low=float(cc[i,0]) if g>1 else None,
                          cluster_high=float(cc[i,1]) if g>1 else None,
                          wins=wins, losses=losses, ties=len(d)-wins-losses,
                          constant=bool(np.ptp(d)==0), few_clusters=g<10,
                          p=None, cluster_p=None)
            if metric in binary:
                if not np.isin([a[:,i],b[:,i]], [0,1]).all():
                    raise ValueError("Not binary")
                record.update(p=mcnemar(wins,losses),
                              cluster_p=sign_test(self.groups @ d) if g>1 else None)
            yield record
