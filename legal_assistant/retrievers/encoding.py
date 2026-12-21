"""Local encoders and exact cosine search, imported lazily."""
import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np

from . import E5, normalize


class Exact:
    def __init__(self, vectors):
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Bad document vector")
        self.matrix = matrix / norms

    def search(self, vector, depth, kb, kind=None):
        scores = self.matrix @ np.asarray(normalize(vector), dtype=np.float32)
        ranked = np.argsort(-scores, kind="stable")
        if kind:
            ranked = [i for i in ranked if kb.docs[kb.chunks[i].doc].kind == kind]
        return [(int(i), float(scores[i])) for i in ranked[:depth]]


class Encoder:
    def __init__(self, config, database=None, model=None):
        self.config, self.database = config, database
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(config.model, revision=config.revision, device="cpu", local_files_only=True)
        self.model = model
        self.tokenizer = model.tokenizer
        self.limit = min(model.max_seq_length, self.tokenizer.model_max_length)
        self.windows = {}
        self.first = {}
        self.misses = 0

    def parts(self, text, role):
        tok = self.tokenizer
        prefix = tok.encode(role+": ", add_special_tokens=False) if self.config.model == E5 else []
        ids = tok.encode(text, add_special_tokens=False, truncation=False)
        step = self.limit - len(prefix) - tok.num_special_tokens_to_add(pair=False)
        if step <= 0:
            raise ValueError("Insufficient encoder context")
        # Build special tokens explicitly, including for fast XLM-R tokenizers.
        for start in range(0, max(1, len(ids)), step):
            piece = ids[start:start+step]
            encoded = tok.build_inputs_with_special_tokens(prefix+piece)
            if len(encoded) > self.limit:
                raise ValueError("Window overflow")
            yield encoded, max(1,len(piece))

    def forward(self, batch):
        import torch
        padded = self.tokenizer.pad({"input_ids": batch}, padding=True, return_tensors="pt",
                                    return_attention_mask=True)
        self.model.eval()
        with torch.inference_mode():
            return self.model(dict(padded))["sentence_embedding"].cpu().numpy()

    def encode(self, texts, role, use_cache=True):
        if role not in ("passage","query"):
            raise ValueError(role)
        cfg = self.config
        identity = [cfg.model, cfg.revision, self.limit, "windows-v1", role]
        keys = {t:hashlib.sha256(json.dumps([identity,t], ensure_ascii=False).encode()).hexdigest()
                for t in dict.fromkeys(texts)}
        table = "encoded_"+role
        vectors, pending = {}, []
        with closing(sqlite3.connect(self.database if use_cache and self.database else ":memory:")) as db, db:
            db.execute(f"CREATE TABLE IF NOT EXISTS {table}(key TEXT PRIMARY KEY, n INTEGER, vec BLOB, first_vec BLOB)")
            for text, key in keys.items():
                row = db.execute(f"SELECT n,vec,first_vec FROM {table} WHERE key=?", (key,)).fetchone()
                if row:
                    self.windows[text], vectors[text], self.first[text] = row[0], np.frombuffer(row[1],"<f4"), np.frombuffer(row[2],"<f4")
                else:
                    pending.extend((text, ids, n) for ids,n in self.parts(text, role))
            self.misses += len(pending)
            pending.sort(key=lambda x:len(x[1]))
            groups = {}
            for i in range(0, len(pending), cfg.batch_size):
                batch = pending[i:i+cfg.batch_size]
                output = self.forward([ids for _,ids,_ in batch])
                for (text,ids,n), v in zip(batch,output):
                    groups.setdefault(text, []).append((ids,n,np.array(normalize(v),dtype="<f4")))
            for text, group in groups.items():
                # First longest piece is the leading window (stable length sort).
                self.first[text] = max(group,key=lambda item:len(item[0]))[2]
                self.windows[text] = len(group)
                v = np.array(normalize(sum(n*x for _,n,x in group)),dtype="<f4")
                vectors[text] = v
                db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?,?,?)",
                           (keys[text],len(group),v.tobytes(),self.first[text].tobytes()))
        result = self.first if cfg.pooling == "first" else vectors
        return [result[t] for t in texts]
