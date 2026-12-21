"""One dedicated local collection per index namespace and configuration."""
import hashlib
import json
from dataclasses import asdict

from . import normalize


class Qdrant:
    def __init__(self, config, kb, vectors, client=None):
        from qdrant_client import QdrantClient, models
        self.client = client or QdrantClient(host="127.0.0.1", port=6333, timeout=60)
        key = json.dumps(asdict(config), sort_keys=True)
        self.name = "legal33_" + hashlib.sha256(key.encode()).hexdigest()[:32]
        dim = len(vectors[0])
        if not self.client.collection_exists(self.name):
            self.client.create_collection(self.name, vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE))
        points = [models.PointStruct(id=i, vector=normalize(v), payload={
            "kind":kb.docs[c.doc].kind, "chunk_id":c.chunk_id, "start":c.start, "end":c.end})
                  for i,(v,c) in enumerate(zip(vectors,kb.chunks))]
        for start in range(0,len(points),128):
            self.client.upsert(self.name, points[start:start+128], wait=True)
        offset = None
        stale = []
        while True:
            records, offset = self.client.scroll(self.name, offset=offset, limit=256,
                                                  with_payload=False, with_vectors=False)
            stale.extend(r.id for r in records if r.id >= len(points))
            if offset is None:
                break
        if stale:
            self.client.delete(self.name, models.PointIdsList(points=stale), wait=True)

    def search(self, vector, depth, kb, kind=None):
        from qdrant_client import models
        filt = None if not kind else models.Filter(must=[
            models.FieldCondition(key="kind", match=models.MatchValue(value=kind))])
        hits = self.client.query_points(self.name, query=normalize(vector), query_filter=filt,
                                        limit=depth, with_payload=False).points
        return sorted(((h.id, h.score) for h in hits), key=lambda x:(-x[1],x[0]))
