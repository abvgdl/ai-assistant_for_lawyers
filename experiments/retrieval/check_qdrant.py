"""Compare live Qdrant against exact neighbors on the same E08 vectors."""
import json
import statistics
import tempfile
from dataclasses import replace
from pathlib import Path

from qdrant_client import QdrantClient

from experiments.retrieval.matrix import snapshot, matrix
from experiments.retrieval.run import timed, percentile
from legal_assistant import Corpus, RetrievalConfig
from legal_assistant.retrievers.encoding import Exact, Encoder
from legal_assistant.retrievers.qdrant import Qdrant


def run(client):
    with tempfile.TemporaryDirectory() as tmp:
        src, _, hashes, splits = snapshot(tmp)
        configs, _, _ = matrix(hashes)
        kb = Corpus(src,chunking=configs["main/E08"]).kb
        cfg = RetrievalConfig(mode="dense",backend="qdrant",namespace="benchmark-e08")
        encoder = Encoder(cfg)
        vectors = encoder.encode([c.search for c in kb.chunks],"passage")
        queries = encoder.encode([r["question"] for r in splits["dev"]],"query")
        exact = Exact(vectors)
        backend,build_ms = timed(Qdrant,cfg,kb,vectors,client)
        repeat,repeat_ms = timed(Qdrant,cfg,kb,vectors,client)
        assert backend.name == repeat.name and client.count(backend.name).count == len(vectors)
        other = replace(cfg,namespace="benchmark-update")
        from kb import KB
        mini = KB(kb.docs,kb.chunks[:3])
        check = Qdrant(other,mini,vectors[:3],client)
        assert check.name != backend.name
        Qdrant(other,KB(kb.docs,kb.chunks[:2]),vectors[1:3],client)
        assert client.count(check.name).count == 2
        assert check.search(vectors[1],1,mini)[0][0] == 0
        assert client.count(backend.name).count == len(vectors)
        for kind in ("law","company"):
            found = backend.search(queries[0],10,kb,kind)
            assert found and all(kb.docs[kb.chunks[i].doc].kind==kind for i,_ in found)
        overlap, slow, fast = [], [], []
        for q in queries:
            a,ta = timed(exact.search,q,10,kb)
            b,tb = timed(backend.search,q,10,kb)
            overlap.append(len(set(dict(a)) & set(dict(b)))/10)
            slow.append(tb)
            fast.append(ta)
        info = client.get_collection(backend.name)
        print("QDRANT", json.dumps(dict(n=len(vectors), neighbors10=statistics.mean(overlap),
            indexed=info.indexed_vectors_count, build=build_ms, repeat=repeat_ms,
            exact_ms=[percentile(fast,p) for p in (.5,.95)], qdrant_ms=[percentile(slow,p) for p in (.5,.95)])))


if __name__=="__main__":
    run(QdrantClient(host="127.0.0.1",port=6333,timeout=60))
