"""Run from repository root with PYTHONHASHSEED=0."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evaluation.metrics import evaluate, positions, validate
from legal_assistant import ChunkingConfig, Corpus, ingestion
from legal_assistant.chunking import TOKEN, TOKENIZER

ROOT = Path("experiments/chunking")
SEED = 32


def configs(revision):
    yield "E00", ChunkingConfig()
    for i, size in enumerate((128, 256, 512, 1024), 1):
        yield f"E0{i}", ChunkingConfig("fixed", size)
    for overlap in (.1, .2, .3):
        yield f"E05-{int(overlap*100)}", ChunkingConfig("sliding_window", 128, overlap=overlap)
    yield "E06", ChunkingConfig("recursive", 128)
    yield "E07", ChunkingConfig("structural", 128)
    yield "E08", ChunkingConfig("structural", 128, include_heading=True)
    if revision:
        yield "E09", ChunkingConfig("semantic", 128, revision=revision)
    for child, parent in ((128, 512), (128, 1024), (256, 1024), (256, None)):
        yield f"E10-{child}-{parent or 'section'}", ChunkingConfig("parent_child", child, parent_tokens=parent)


def percentile(values, q):
    return sorted(values)[round(q*(len(values)-1))]


def measure(source, db, cfg):
    times = {}
    for phase in ("cold", "warm"):
        total = 0

        def timed(func):
            def wrapper(*args, **kwargs):
                nonlocal total
                start = time.perf_counter()
                result = func(*args, **kwargs)
                total += time.perf_counter()-start
                return result
            return wrapper

        start = time.perf_counter()
        with patch.object(ingestion, "split", timed(ingestion.split)), \
             patch.object(ingestion.K, "parse_document", timed(ingestion.K.parse_document)):
            corpus = Corpus(source, database=db, chunking=cfg)
        times[phase+"_ms"] = 1000*(time.perf_counter()-start)
        times[phase+"_parse_split_ms"] = total*1000
        start = time.perf_counter()
        idx = ingestion.Index(corpus.kb)
        times[phase+"_index_ms"] = 1000*(time.perf_counter()-start)
        if idx.postings != corpus.index.postings:
            raise RuntimeError("cached index mismatch")
    times["index_bytes"] = len(pickle.dumps((idx.lens, idx.idf, idx.postings), protocol=4))
    times["db_bytes"] = db.stat().st_size
    return corpus, times


def calculate(corpus, rows, expand):
    spans, keys, sizes = [], [], []
    docs = {corpus.ids[d.idx]: d.text for d in corpus.kb.docs}
    for c in corpus.kb.chunks:
        doc = corpus.ids[c.doc]
        a, b = (c.parent_start, c.parent_end) if expand else (c.start, c.end)
        keys.append((doc, a, b))
        spans.append(positions(docs[doc], doc, a, b) if a >= 0 else [])
        sizes.append(len(spans[-1]))
    results, latency, duplication = {}, [], []
    for row in rows:
        gold = [set(positions(docs[e["doc_id"]], e["doc_id"], e["start"], e["end"]))
                for e in row["gold_evidence"]]
        start = time.perf_counter_ns()
        ranked = corpus.index.bm25(row["question"])
        latency.append((time.perf_counter_ns()-start)/1e6)
        seen, hits = set(), []
        for i, _ in ranked:
            if expand and keys[i] in seen:
                continue
            seen.add(keys[i])
            hits.append(spans[i])
        top = [p for h in hits[:5] for p in h]
        duplication.append(1-len(set(top))/max(1,len(top)) if top else 0)
        results[row["query_id"]] = evaluate(gold, hits)
    stats = {k: statistics.mean(r[k] for r in results.values()) for k in next(iter(results.values()))}
    stats.update(p50_ms=percentile(latency,.5), p95_ms=percentile(latency,.95),
                 repeat5=statistics.mean(duplication))
    if not expand:
        stats.update(chunks=len(sizes), mean_tokens=statistics.mean(sizes),
                     duplication=sum(sizes)/max(1,len(set().union(*spans))),
                     token_p50=percentile(sizes,.5), token_p95=percentile(sizes,.95))
    return results, stats, sizes


def interval(results, baseline, metric):
    rng = random.Random(SEED)
    diff = [r[metric]-baseline[q][metric] for q, r in results.items()]
    means = [sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(2000)]
    return [percentile(means,p) for p in (.025,.975)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--e5-revision", help="Cached model commit SHA")
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "experiments.chunking.run", *sys.argv[1:]],
                  dict(os.environ, PYTHONHASHSEED="0"))
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    manifest = dict(run_id=datetime.now(timezone.utc).isoformat(), seed=SEED, tokenizer=TOKENIZER,
                    git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    python=sys.version, platform=platform.platform(), configs={}, datasets={}, results={})
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/"source"
        source.mkdir()
        for folder in ("data/rf","examples/procurement"):
            shutil.copytree(folder,source/Path(folder).name)
        corpus = Corpus(source)
        docs = {corpus.ids[d.idx]:d.text for d in corpus.kb.docs}
        manifest["corpus"] = hashlib.sha256(json.dumps(docs,sort_keys=True).encode()).hexdigest()
        splits = {}
        for split in ("dev","test"):
            raw = Path(f"evaluation/datasets/chunking_{split}.jsonl").read_bytes()
            manifest["datasets"][split] = hashlib.sha256(raw).hexdigest()
            splits[split] = [json.loads(line) for line in raw.splitlines()]
        validate(splits, docs)
        configs_by_id = dict(configs(args.e5_revision))
        for split, rows in splits.items():
            all_scores, summary, lengths = {}, {}, {}
            for name, cfg in configs_by_id.items():
                corpus, costs = measure(source, Path(tmp)/f"{split}-{name}.sqlite", cfg)
                manifest["configs"][name] = asdict(cfg)
                for expand in ([False, True] if cfg.strategy == "parent_child" else [False]):
                    key = name+"-child" if cfg.strategy == "parent_child" and not expand else name
                    scores, means, sizes = calculate(corpus, rows, expand)
                    all_scores[key] = scores
                    if not expand:
                        lengths[name] = sizes
                        index_stats = {k:means[k] for k in ("chunks","mean_tokens","duplication","token_p50","token_p95")}
                    summary[key] = {**means, **costs, **index_stats}
                    for metric in ("complete@5","budget1024"):
                        summary[key][metric+"_ci_vs_E00"] = interval(scores, all_scores["E00"], metric)
                    print(split, key, *(round(means[k],3) for k in ("recall@5","complete@5","budget1024")))
            manifest["results"][split] = summary
            with (out/f"{split}.csv").open("w",newline="") as file:
                writer = csv.writer(file,lineterminator="\n")
                writer.writerow(["config","query_id",*next(iter(all_scores["E00"].values()))])
                for name, values in all_scores.items():
                    for q, metrics in values.items():
                        writer.writerow([name,q,*[round(v,6) for v in metrics.values()]])
            if split == "dev":
                (out/"sizes.json").write_text(json.dumps(lengths))
                # Best non-legacy in each family, then the top three families.
                best = {}
                for key in configs_by_id:
                    if key == "E00":
                        continue
                    family = "fixed" if key in ("E01","E02","E03","E04") else key[:3]
                    rank = (summary[key]["budget1024"], summary[key]["complete@5"], -summary[key]["index_bytes"])
                    best[family] = max(best.get(family,((), "")),(rank,key))
                selected = ["E00"]+[key for _,key in sorted(best.values(),reverse=True)[:3]]
                configs_by_id = {k:configs_by_id[k] for k in selected}
    manifest["elapsed_s"] = time.perf_counter()-start
    (out/"summary.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
