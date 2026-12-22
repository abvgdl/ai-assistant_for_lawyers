"""Retrospective comparisons for the archived 3.2–3.4 runs."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

from evaluation.paired import Paired, holm
from experiments.reranking.cases import build
from experiments.reranking.statutes import QUESTIONS, PREFIX

ROOT = Path("experiments/chunking/results")
DATA = Path("archive")
OUT = Path("statistics-results")
BINARY = ("budget512", "budget1024", "budget2048", "complete@5")
METRICS = (*BINARY, "recall@5", "mrr@5", "precision@5")
ROWS = []
FILES = {}


def record(path):
    FILES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read(path):
    return json.loads(record(path).read_text())


def labels(split):
    path = record(Path(f"evaluation/datasets/chunking_{split}.jsonl"))
    return {r["query_id"]:{e["doc_id"] for e in r["gold_evidence"]}
            for r in map(json.loads,path.read_text().splitlines())}


def table(path):
    data = {}
    with (gzip.open if path.suffix == ".gz" else open)(record(path),"rt") as f:
        for row in csv.DictReader(f):
            cell = row.get("cell",row.get("config"))
            if row.get("level") == "child":
                cell += "/child"
            q = row.get("qid",row.get("query_id"))
            if q in data.setdefault(cell,{}):
                raise ValueError((path,cell,q))
            data[cell][q] = {m:float(row[m]) for m in METRICS if m in row}
    return data


def compare(engine, stage, split, base, alt, a, b):
    metrics = [m for m in METRICS if m in next(iter(a.values())) and m in next(iter(b.values()))]
    if not set(BINARY) <= set(metrics):
        raise ValueError("Missing binary metric")
    for row in engine.compare(a,b,metrics,BINARY):
        ROWS.append(dict(stage=stage, split=split, control=base, variant=alt, **row))


def earlier(split):
    engine = Paired(labels(split))
    for folder, stage in [(ROOT,"3.2"), (ROOT/"parent_child","3.2-pc")]:
        if stage.endswith("pc") and split=="test":
            continue
        data = table(folder/f"{split}.csv")
        for name, rows in data.items():
            if name!="E00":
                compare(engine,stage,split,"E00",name,data["E00"],rows)
            if name+"-child" in data:
                compare(engine,stage,split,name+"-child",name,data[name+"-child"],rows)
            if stage.endswith("pc") and name not in ("E00","E08"):
                compare(engine,stage,split,"E08",name,data["E08"],rows)

    e5 = table(DATA/"retrieval-cpu"/f"{split}.csv.gz")
    for model in (["E5","BGE"] if split=="dev" else ["E5"]):
        data = e5 if model=="E5" else table(DATA/"retrieval-bge"/"dev.csv.gz")
        for name, rows in data.items():
            if name.endswith("/child"):
                compare(engine,"3.3-"+model,split,name,name[:-6],rows,data[name[:-6]])
                continue
            prefix, mode = name.rsplit("/",1)
            controls = {prefix+"/bm25","main/E08/bm25","main/E08/"+mode}
            for base in sorted((controls & data.keys()) - {name}):
                compare(engine,"3.3-"+model,split,base,name,data[base],rows)
            if model=="BGE" and mode!="bm25":
                compare(engine,"3.3-model",split,"E5/"+name,"BGE/"+name,e5[name],rows)


def sources(suite,split):
    if suite=="previous":
        return labels("test")
    if suite=="new":
        result = {}
        for i,line in enumerate(QUESTIONS.splitlines(),1):
            part, code, a, b, _ = line.split(" ",4)
            if part==split:
                result[f"law{i:02}"] = {PREFIX[code]+x.split(":")[0].replace(".","-") for x in (a,b)}
        return result
    return {r["query_id"]:{r["family"]} for r in build()[1][split]}


def reranking(suite,split):
    engine = Paired(sources(suite,split))
    stage = "3.4-"+suite
    saved = {}
    digest = None
    for depth in (10,30):
        folder = DATA/(f"reranking-metrics-{depth}" if suite=="contracts" else f"statutes-{suite}-{depth}")
        path, = folder.rglob(split+".json")
        meta = read(path.with_name("manifest.json"))
        if meta["depth"]!=depth or meta["corpus"]!="e22e0563acbfd60f35ea9ecaebb0b724c19456f7011094131e304ff738aa219c":
            raise ValueError(folder)
        if digest and digest != meta["queries"]:
            raise ValueError("Different question sets")
        digest = meta["queries"]
        results = read(path)
        for mode in ("bm25","hybrid"):
            group = [r for r in results if r["mode"]==mode]
            if len(group)!=len(engine.ids):
                raise ValueError((path,mode))
            def scores(key):
                # pool_complete depends on depth even when the ranking is unchanged.
                return {r["id"]:{m:r["metrics"][key][m] for m in METRICS} for r in group}
            base = scores("base")
            if depth==10:
                saved[mode] = base
                if mode=="hybrid":
                    compare(engine,stage,split,"bm25",mode,saved["bm25"],base)
            elif saved[mode]!=base:
                raise ValueError((suite,split,mode,"Control changed across depths"))
            for key in ("ce","blend"):
                compare(engine,stage,split,mode,f"{mode}/{key}{depth}",base,scores(key))


def main():
    OUT.mkdir(exist_ok=True)
    for split in ("dev","test"):
        earlier(split)
        for suite in ("contracts","new"):
            reranking(suite,split)
    reranking("previous","previous")
    for split in ("dev","test","previous"):
        for key in ("p","cluster_p"):
            family = [r for r in ROWS if r["split"]==split and r[key] is not None]
            for r,p in zip(family,holm([r[key] for r in family])):
                r[key+"_holm"] = p
            print("FAMILY35",split,key,len(family),sum(r[key+"_holm"]<=.05 for r in family))
    with (OUT/"comparisons.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(ROWS[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(ROWS)
    (OUT/"inputs.json").write_text(json.dumps(FILES,indent=2))
    print("TOTAL35",len(ROWS))
    for r in ROWS:
        if any(r.get(k,1) <= .05 for k in ("p_holm","cluster_p_holm")):
            print("ADJUSTED35",json.dumps(r))
        if r["split"]=="dev" or r["metric"] not in ("budget1024","complete@5","mrr@5","recall@5"):
            continue
        if r["control"] in ("hybrid","bm25","E00","main/E08/bm25") and r["variant"] in (
            "E08","main/E08/hybrid","pc/E19/hybrid","hybrid","hybrid/ce10","hybrid/ce30"):
            print("STAT35",json.dumps(r))


if __name__=="__main__":
    main()
