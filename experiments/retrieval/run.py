"""Separate smoke, development, freeze and test commands. No automatic test selection."""
import argparse
import csv
import gzip
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from evaluation.metrics import positions, evaluate
from experiments.chunking.run import percentile
from experiments.retrieval.matrix import P, HERE, snapshot, sha, matrix, audit
from legal_assistant import Corpus, Retriever, RetrievalConfig
from legal_assistant.retrievers import combine

CLOCK = time.perf_counter


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


def timed(fn, *args):
    start = CLOCK()
    value = fn(*args)
    return value, (CLOCK()-start)*1000


def aggregate(rows):
    return {k:statistics.mean(r[k] for r in rows) for k in rows[0]}


def ranking_spans(corpus, docs, parents):
    cache, spans = {}, []
    for c in corpus.kb.chunks:
        doc = corpus.ids[c.doc]
        a,b = (c.parent_start,c.parent_end) if parents else (c.start,c.end)
        key = (doc,a,b)
        if key not in cache:
            cache[key] = positions(docs[doc],doc,a,b) if a >= 0 else []
        spans.append((key,cache[key]))
    return spans


def score(spans, ranking, gold, expand):
    seen, hits = set(), []
    for i,_ in ranking:
        key, tokens = spans[i]
        if expand and key in seen:
            continue
        seen.add(key)
        hits.append(tokens)
    values = evaluate(gold,hits)
    ranks = [next((j for j,h in enumerate(hits,1) if evidence.intersection(h)),0) for evidence in gold]
    return values, ranks


def freeze(out):
    dev = json.loads((out/"dev.json").read_text())
    if any(r["status"]!="ok" for r in dev["cells"].values()):
        raise ValueError("Incomplete development matrix")
    winners = {}
    for mode in P["modes"]:
        candidates = [(r["metrics"]["budget1024"], r["metrics"]["complete@5"], -r["p95_ms"], key)
                      for key,r in dev["cells"].items() if key.endswith("/"+mode)]
        winners[mode] = max(candidates)[-1]
    control = winners["bm25"].rsplit("/",1)[0]
    selected = sorted(set(["main/E00/bm25",*winners.values(),control+"/dense",control+"/hybrid"]))
    dump(out/"finalists.json",dict(selected=selected,winners=winners,dev_sha=sha((out/"dev.json").read_bytes()),
                                   manifest_sha=sha((out/"manifest.json").read_bytes())))


def summarize(metrics, times):
    result = {"status":"ok","metrics":aggregate(metrics)}
    for k in times[0]:
        values = [t[k] for t in times]
        result[k+"50_ms"] = percentile(values,.5)
        result[k+"95_ms"] = percentile(values,.95)
    return result


def trial(stage, out, source, docs, splits, configs, prior, manifest, encoder, cfg):
    smoke = stage=="smoke"
    dev = stage=="dev"
    rows = splits["test" if stage=="test" else "dev"]
    selected = manifest["expected"]
    if smoke:
        rows = rows[:3]
        selected = ["main/E08/bm25","pc/E19/bm25"]
    if stage=="test":
        lock = json.loads((out/"finalists.json").read_text())
        if (lock["dev_sha"] != sha((out/"dev.json").read_bytes()) or
                lock["manifest_sha"] != sha((out/"manifest.json").read_bytes()) or
                json.loads((out/"manifest.json").read_text()) != manifest):
            raise ValueError("Finalist lock mismatch")
        selected = lock["selected"]
    else:
        dump(out/"manifest.json",manifest)
    metadata = dict(sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    python=sys.version, platform=platform.platform(),cpu=platform.processor(),
                    threads=os.getenv("OMP_NUM_THREADS"), packages={}, cells={}, chunks={}, audits=0)
    for pkg in ("torch","numpy","sentence-transformers","transformers","qdrant-client"):
        try:
            metadata["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    if Path("/proc/cpuinfo").exists():
        metadata["cpu"] = next((x for x in Path("/proc/cpuinfo").read_text().splitlines()
                                if x.startswith("model name")),metadata["cpu"])
    gold = {r["query_id"]:[set(positions(docs[e["doc_id"]],e["doc_id"],e["start"],e["end"]))
                            for e in r["gold_evidence"]] for r in rows}
    queries = {}
    if encoder is not None:
        for r in rows:
            vec, ms = timed(encoder.encode,[r["question"]],"query",False)
            queries[r["query_id"]] = (vec[0],ms)
        metadata["query_cache_fill_ms"] = timed(encoder.encode,[r["question"] for r in rows],"query")[1]
        metadata["query_cache_warm_ms"] = timed(encoder.encode,[r["question"] for r in rows],"query")[1]
    records = []
    for key, chunk_cfg in configs.items():
        modes = [m for m in P["modes"] if key+"/"+m in selected]
        if not modes:
            continue
        print(stage,key,flush=True)
        if encoder is None:
            for mode in modes:
                if mode!="bm25" or chunk_cfg.strategy=="semantic":
                    metadata["cells"][key+"/"+mode] = dict(status="skipped",reason="encoder unavailable")
            modes = [m for m in modes if m=="bm25" and chunk_cfg.strategy!="semantic"]
            if not modes:
                continue
        t0 = CLOCK()
        corpus = Corpus(source,chunking=chunk_cfg)
        chunks = corpus.kb.chunks
        texts = [c.search for c in chunks]
        pc = chunk_cfg.strategy=="parent_child"
        spans = ranking_spans(corpus,docs,False)
        parents = ranking_spans(corpus,docs,True) if pc else None
        costs = dict(count=len(chunks), prepare_ms=(CLOCK()-t0)*1000,
                     snapshot=sha(json.dumps([(c.doc,c.search,c.start,c.end,c.parent_start,c.parent_end)
                                               for c in chunks]).encode()))
        metadata["chunks"][key] = costs
        engine = Retriever(corpus.index,cfg,encoder)
        first = None
        if set(modes)-{"bm25"}:
            misses = encoder.misses
            vectors,costs["encode_ms"] = timed(encoder.encode,texts,"passage")
            costs["new_windows"] = encoder.misses-misses
            costs["warm_ms"] = timed(encoder.encode,texts,"passage")[1]
            costs["overflow"] = sum(encoder.windows[t]>1 for t in texts)
            costs["index_ms"] = timed(engine.build,vectors)[1]
            costs["bytes"] = engine.backend.matrix.nbytes
            if dev and costs["overflow"]:
                first = Retriever(corpus.index,cfg)
                first.build([encoder.first[t] for t in texts])
        results, children, latencies, extra = {}, {}, {}, {}
        for row in rows:
            query, qid = row["question"], row["query_id"]
            sparse, bm = timed(corpus.index.bm25,query)
            if stage!="test":
                for child in ([True,False] if pc else [False]):
                    values,_ = score(parents if pc and not child else spans,sparse,gold[qid],pc and not child)
                    metadata["audits"] += audit(prior,manifest["aliases"][key],child,qid,values)
            sparse = sparse[:cfg.depth]
            rankings = {"bm25":sparse}
            embedding = dense_time = fusion_time = 0.
            if set(modes)-{"bm25"}:
                vector, embedding = queries[qid]
                dense,dense_time = timed(engine.dense,vector)
                rankings["dense"] = dense
                if "hybrid" in modes:
                    rankings["hybrid"],fusion_time = timed(combine,sparse,dense,cfg)
                if dev:
                    for w in P["weights_dense"]:
                        rankings[f"w{w}"] = combine(sparse,dense,replace(cfg,fusion="weighted",dense_weight=w))
                    if first:
                        short = first.dense(vector)
                        rankings["first_dense"] = short
                        rankings["first_hybrid"] = combine(sparse,short,cfg)
            for mode,ranked in rankings.items():
                primary = mode in modes
                if not primary and mode in P["modes"]:
                    continue
                values,ranks = score(parents if pc else spans,ranked,gold[qid],pc)
                if not primary:
                    extra.setdefault(mode,[]).append(values["budget1024"])
                    continue
                cell = key+"/"+mode
                results.setdefault(cell,[]).append(values)
                sparse_ms = bm if mode!="dense" else 0.
                dense_ms = dense_time if mode!="bm25" else 0.
                q_ms = embedding if mode!="bm25" else 0.
                f_ms = fusion_time if mode=="hybrid" else 0.
                latencies.setdefault(cell,[]).append(dict(p=q_ms+sparse_ms+dense_ms+f_ms, query=q_ms,
                                                         sparse=sparse_ms,dense=dense_ms,fusion=f_ms))
                records.append((cell,qid,"context",ranks,values))
                if pc:
                    child,cranks = score(spans,ranked,gold[qid],False)
                    children.setdefault(cell,[]).append(child)
                    records.append((cell,qid,"child",cranks,child))
        costs["sensitivity"] = {k:statistics.mean(v) for k,v in extra.items()}
        for cell, values in results.items():
            summary = summarize(values,latencies[cell])
            if pc:
                summary["child"] = aggregate(children[cell])
            metadata["cells"][cell] = summary
    if sorted(metadata["cells"]) != sorted(selected):
        raise ValueError("Missing or unexpected cells")
    if encoder:
        metadata["cache_bytes"] = Path(encoder.database).stat().st_size
        metadata["encoder_limit"] = encoder.limit
    with gzip.open(out/(stage+".csv.gz"),"wt",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["cell","qid","level","first_overlap",*records[0][-1]])
        for key,qid,level,ranks,values in records:
            writer.writerow([key,qid,level,"|".join(map(str,ranks)),*(round(v,6) for v in values.values())])
    dump(out/(stage+".json"),metadata)
    print("cells",len(selected),"audits",metadata["audits"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","dev","freeze","test"])
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--sparse-only",action="store_true")
    parser.add_argument("--cache",type=Path,default=Path(".cache/embeddings33.sqlite"))
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED")!="0":
        os.execve(sys.executable,[sys.executable,"-m","experiments.retrieval.run",*sys.argv[1:]],
                  dict(os.environ,PYTHONHASHSEED="0"))
    if args.stage=="freeze":
        return freeze(args.out)
    args.out.mkdir(exist_ok=True,parents=True)
    cfg = RetrievalConfig(mode="hybrid",model=P["model"],revision=P["revision"],depth=P["depth"],rrf_k=P["rrf_k"])
    with tempfile.TemporaryDirectory() as tmp:
        source,docs,hashes,splits = snapshot(tmp)
        configs, prior, manifest = matrix(hashes)
        encoder = None
        if args.stage!="smoke" and not args.sparse_only:
            from legal_assistant.retrievers.encoding import Encoder
            args.cache.parent.mkdir(exist_ok=True,parents=True)
            encoder = Encoder(cfg,args.cache)
        trial(args.stage,args.out,source,docs,splits,configs,prior,manifest,encoder,cfg)


if __name__=="__main__":
    main()
