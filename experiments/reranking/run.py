"""Fixed comparisons. No tuning or selection on either split."""
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from experiments.reranking.cases import build

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
DEPTH = int(os.environ.get("RERANK_DEPTH", "10"))
if DEPTH not in (10, 30):
    raise ValueError("Supported reranking depths: 10 and 30")


def reorder(ranking, logits, blend=False):
    n = min(len(ranking), DEPTH)
    if len(logits) != n or not all(map(math.isfinite, logits)):
        raise ValueError("Expected one finite score per candidate")
    order = sorted(range(n), key=lambda i: -logits[i])
    if blend:
        ranks = {i: j for j, i in enumerate(order)}
        order = sorted(range(n), key=lambda i: -(1/(61+i) + 1/(61+ranks[i])))
    return [ranking[i] for i in order] + ranking[n:]


class CrossEncoder:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        options = dict(revision=REV, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, **options).eval()
        self.truncated = 0

    def __call__(self, question, passages):
        import torch
        with torch.inference_mode():
            inputs = self.tokenizer([question]*len(passages), passages, padding=True,
                                    truncation=False, return_tensors="pt")
            if inputs.input_ids.shape[1] > 512:
                self.truncated += int((inputs.attention_mask.sum(1) > 512).sum())
                inputs = self.tokenizer([question]*len(passages), passages, padding=True,
                                        truncation="only_second", max_length=512, return_tensors="pt")
            return self.model(**inputs).logits.flatten().tolist()


def run(tmp):
    from evaluation.metrics import positions, validate
    from experiments.retrieval.run import timed, aggregate, score, ranking_spans, dump, percentile, sha
    from legal_assistant import Corpus, ChunkingConfig, RetrievalConfig, Retriever
    from legal_assistant.retrievers import combine
    from legal_assistant.retrievers.encoding import Encoder

    out = Path(__file__).parent/"results"
    suite = os.environ.get("STATUTE_SUITE")
    if suite:
        if suite not in ("new", "previous"):
            raise ValueError(suite)
        out = out/f"{suite}-{DEPTH}"
    out.mkdir(parents=True, exist_ok=True)
    source = tmp/"source"
    source.mkdir()
    for folder in ("data/rf", "examples/procurement"):
        shutil.copytree(folder, source/Path(folder).name)
    extra, splits = build()
    for name, text in extra.items():
        (source/(name+".txt")).write_text(text, encoding="utf-8")
    corpus = Corpus(source, chunking=ChunkingConfig("structural", 128, include_heading=True))
    docs = {corpus.ids[d.idx]: d.text for d in corpus.kb.docs}
    validate(splits, extra)
    validate(splits, docs)
    if suite:
        from experiments.reranking.statutes import statutes
        datasets = statutes(docs)
        splits = {k:v for k,v in datasets.items() if (k == "previous") == (suite == "previous")}
        dump(out/"labels.json", {k:[dict(query_id=row["query_id"], question=row["question"],
             spans=[(e["doc_id"], e["start"], e["end"]) for e in row["gold_evidence"]]) for row in rows]
             for k,rows in splits.items()})
    chunks = corpus.kb.chunks
    spans = ranking_spans(corpus, docs, False)
    cfg = RetrievalConfig(mode="hybrid")
    encoder = Encoder(cfg, tmp/"vectors.sqlite")
    engine = Retriever(corpus.index, cfg, encoder)
    engine.prepare()
    ce = CrossEncoder()
    ce("проверка", ["прогрев"])
    meta = dict(depth=DEPTH, documents=len(docs), chunks=len(chunks), revision=REV, encoder=cfg.revision,
                corpus=sha(json.dumps(docs, sort_keys=True).encode()),
                queries=sha(json.dumps(splits, sort_keys=True).encode()))
    print("META34", meta)
    for split, rows in splits.items():
        data = []
        for row in rows:
            q = row["question"]
            gold = [set(positions(docs[e["doc_id"]], e["doc_id"], e["start"], e["end"]))
                    for e in row["gold_evidence"]]
            sparse = engine.sparse(q)
            dense = engine.dense(encoder.encode([q], "query")[0])
            for mode, baseline in (("bm25", sparse), ("hybrid", combine(sparse, dense, cfg))):
                head = baseline[:DEPTH]
                logits, ms = timed(ce, q, [chunks[i].search for i, _ in head])
                metrics, orders = {}, {}
                for key, ranking in (("base", baseline), ("ce", reorder(baseline, logits)),
                                     ("blend", reorder(baseline, logits, True))):
                    metrics[key] = score(spans, ranking, gold, False)[0]
                    pool = set().union(*(spans[i][1] for i, _ in head))
                    metrics[key]["pool_complete"] = int(all(e <= pool for e in gold))
                    orders[key] = [int(i) for i, _ in ranking[:DEPTH]]
                data.append(dict(id=row["query_id"], kind=row["kind"], family=row["family"],
                                 mode=mode, metrics=metrics, orders=orders, logits=logits, ms=ms))
        dump(out/(split+".json"), data)
        for mode in ("bm25", "hybrid"):
            group = [d for d in data if d["mode"] == mode]
            for key in ("base", "ce", "blend"):
                avg = aggregate([d["metrics"][key] for d in group])
                if suite:
                    for code in ("gk","pd","tk"):
                        subset = [d for d in group if d["family"] == code]
                        print("LAW", split, mode, key, code, len(subset),
                              sum(d["metrics"][key]["budget1024"] for d in subset))
                def changed(delta):
                    return [d["id"] for d in group if d["metrics"][key]["budget1024"]
                            - d["metrics"]["base"]["budget1024"] == delta]
                print("ROW34", split, mode, key, json.dumps(dict(
                    metrics={k:round(avg[k], 5) for k in ("budget512","budget1024","budget2048",
                             "pool_complete","complete@5","complete@10","mrr@5","recall@5")},
                    hits=[d["id"] for d in group if d["metrics"][key]["budget1024"]],
                    wins=changed(1), losses=changed(-1),
                    ms=[round(percentile([d["ms"] for d in group], p)) for p in (.5,.95)])))
    meta["truncated"] = ce.truncated
    print("TRUNC34", ce.truncated)
    dump(out/"manifest.json", meta)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["prepare"]:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REV, allow_patterns=["*.json","*.model","*.txt","model.safetensors"])
        CrossEncoder()
    elif not sys.argv[1:]:
        with tempfile.TemporaryDirectory() as folder:
            run(Path(folder))
    else:
        raise SystemExit("Expected prepare or no arguments")
