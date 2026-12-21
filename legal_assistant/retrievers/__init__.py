"""Independent retrieval for explicit corpora. Provider-based generation stays in index.py."""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

E5 = "intfloat/multilingual-e5-small"
REV = "fd1525a9fd15316a2d503bf26ab031a61d056e98"


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "bm25"
    model: str = E5
    revision: str = REV
    depth: int = 80
    rrf_k: int = 60
    fusion: str = "rrf"
    dense_weight: float = .5
    backend: str = "exact"
    batch_size: int = 16
    pooling: str = "mean"
    fallback: bool = False
    namespace: str = "default"

    def __post_init__(self):
        if self.mode not in ("bm25", "dense", "hybrid") or self.backend not in ("exact", "qdrant"):
            raise ValueError("Unknown mode/backend")
        if self.fusion not in ("rrf", "weighted") or self.pooling not in ("mean", "first"):
            raise ValueError("Unknown fusion/pooling")
        if not 0 <= self.dense_weight <= 1 or not self.revision:
            raise ValueError("Invalid weight/revision")
        if any(type(i) is not int or i <= 0 for i in (self.depth, self.batch_size, self.rrf_k)):
            raise ValueError("Invalid retrieval parameters")


def normalize(vector):
    norm = math.sqrt(sum(float(x)**2 for x in vector))
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding")
    return [float(x)/norm for x in vector]


def combine(sparse, dense, config):
    scores = {}
    for ranking, weight in ((sparse, 1-config.dense_weight), (dense, config.dense_weight)):
        if not ranking:
            continue
        hi, lo = ranking[0][1], ranking[-1][1]
        for rank, (i, value) in enumerate(ranking[:config.depth], 1):
            if config.fusion == "rrf":
                gain = 1/(config.rrf_k+rank)
            else:
                gain = weight*((value-lo)/(hi-lo) if hi > lo else 1.)
            scores[i] = scores.get(i, 0.) + gain
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:config.depth]


class Retriever:
    def __init__(self, index, config, encoder=None):
        self.index, self.config = index, config
        self.encoder = encoder
        self.backend = None
        self.actual = config.mode

    def prepare(self):
        if self.encoder is None:
            from .encoding import Encoder
            self.encoder = Encoder(self.config, self.index.database)
        vectors = self.encoder.encode([c.search for c in self.index.kb.chunks], "passage")
        self.build(vectors)

    def build(self, vectors):
        from .encoding import Exact
        if not len(vectors) or len(vectors) != len(self.index.kb.chunks):
            raise ValueError("Incomplete document embeddings")
        if self.config.backend == "qdrant":
            from .qdrant import Qdrant
            backend = Qdrant(self.config, self.index.kb, vectors)
        else:
            backend = Exact(vectors)
        self.backend = backend

    def sparse(self, query, kind=None):
        kb = self.index.kb
        return [(i,v) for i,v in self.index.bm25(query)
                if kind is None or kb.docs[kb.chunks[i].doc].kind == kind][:self.config.depth]

    def dense(self, vector, kind=None):
        if self.backend is None or vector is None:
            raise ValueError("Dense index or query vector missing")
        return self.backend.search(vector, self.config.depth, self.index.kb, kind)

    def rank(self, query, kind=None):
        cfg = self.config
        sparse, dense = [], []
        actual = cfg.mode
        if cfg.mode != "dense":
            sparse = self.sparse(query, kind)
        if cfg.mode != "bm25":
            try:
                if self.backend is None:
                    self.prepare()
                dense = self.dense(self.encoder.encode([query], "query")[0], kind)
            except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
                if not cfg.fallback:
                    raise RuntimeError(f"Retrieval failed: {exc}") from exc
                actual, sparse = "bm25", self.sparse(query, kind)
        self.actual = actual
        ranked = combine(sparse, dense, cfg) if actual == "hybrid" else (dense if actual == "dense" else sparse)
        details = {}
        for name, rows in (("bm25", sparse), ("dense", dense)):
            for pos, (idx, score) in enumerate(rows, 1):
                row = details.setdefault(idx, {})
                row[name], row[name+"_rank"] = score, pos
        for rank, (idx, score) in enumerate(ranked, 1):
            info = dict(details[idx], requested_mode=cfg.mode, actual_mode=actual, rank=rank)
            if actual == "hybrid":
                info[cfg.fusion+"_score"] = score
            yield idx, info
