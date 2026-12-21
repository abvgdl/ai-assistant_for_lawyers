"""Optional CPU encoder. Cache normalized embeddings independently of split thresholds."""
import hashlib
import json
from functools import lru_cache


@lru_cache(maxsize=1)
def encoder(model, revision):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model, revision=revision, device="cpu", local_files_only=True)


def similarities(texts, config, db):
    if len(texts) < 2:
        return []
    if db is not None:
        db.execute("CREATE TABLE IF NOT EXISTS sentence_vectors(id TEXT PRIMARY KEY, vector TEXT)")
    vectors, pending, keys = {}, {}, []
    for text in texts:
        key = hashlib.sha256(json.dumps([config.model, config.revision, "passage-v1", text]).encode()).hexdigest()
        keys.append(key)
        row = db.execute("SELECT vector FROM sentence_vectors WHERE id=?", (key,)).fetchone() if db is not None else None
        if row:
            vectors[key] = json.loads(row[0])
        else:
            pending[key] = "passage: " + text
    if pending:
        model = encoder(config.model, config.revision)
        batch = model.encode(list(pending.values()), batch_size=config.batch_size, normalize_embeddings=True)
        for key, vector in zip(pending, batch):
            vectors[key] = vector.tolist()
            if db is not None:
                db.execute("INSERT INTO sentence_vectors VALUES (?,?)", (key, json.dumps(vectors[key])))
    return [sum(x*y for x, y in zip(vectors[a], vectors[b])) for a, b in zip(keys, keys[1:])]
