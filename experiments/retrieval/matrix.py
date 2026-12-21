"""Reconcile the 3.2 generators, summaries, aliases and query-level baselines."""
import csv
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from experiments.chunking.run import configs, ROOT
from experiments.chunking.parent_child import variants
from evaluation.metrics import validate
from legal_assistant import ChunkingConfig, Corpus

HERE = Path(__file__).parent
P = json.loads((HERE/"protocol.json").read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(tmp):
    source = Path(tmp)/"source"
    source.mkdir()
    for folder in ("data/rf", "examples/procurement"):
        shutil.copytree(folder,source/Path(folder).name)
    corpus = Corpus(source)
    docs = {corpus.ids[d.idx]:d.text for d in corpus.kb.docs}
    hashes = {"corpus":sha(json.dumps(docs,sort_keys=True).encode())}
    splits = {}
    for name in ("dev","test"):
        raw = Path(f"evaluation/datasets/chunking_{name}.jsonl").read_bytes()
        splits[name] = [json.loads(line) for line in raw.splitlines()]
        hashes[name] = sha(raw)
    validate(splits,docs)
    return source, docs, hashes, splits


def matrix(hashes):
    configs_by_id, aliases, seen, gold = {}, {}, {}, {}
    for origin, folder, gen in (("main", ROOT/"results", configs(P["semantic_revision"])),
                                 ("pc", ROOT/"results/parent_child", variants())):
        old = json.loads((folder/"summary.json").read_text())
        if old["corpus"] != hashes["corpus"] or (old["datasets"] if origin=="main" else
                {"dev":old["dev_sha256"],"test":hashes["test"]}) != {k:hashes[k] for k in ("dev","test")}:
            raise ValueError("3.2 snapshot changed")
        generated = dict(gen)
        if set(old["configs"]) != set(generated)-{"E09"}:
            raise ValueError("3.2 configuration drift")
        for name, cfg in generated.items():
            if name in old["configs"] and cfg != ChunkingConfig(**old["configs"][name]):
                raise ValueError(name)
            alias = origin+"/"+name
            key = seen.setdefault(cfg,alias)
            configs_by_id[key] = cfg
            aliases.setdefault(key,[]).append(alias)
        with (folder/"dev.csv").open() as f:
            for row in csv.DictReader(f):
                alias = origin+"/"+row.pop("config")
                gold.setdefault(alias,{})[row.pop("query_id")] = row
    if len(configs_by_id) != 27:
        raise ValueError("Review the changed matrix before running")
    expected = [key+"/"+mode for key in configs_by_id for mode in P["modes"]]
    return configs_by_id, gold, dict(hashes=hashes, protocol=P, aliases=aliases,
                                    configs={k:asdict(v) for k,v in configs_by_id.items()}, expected=expected)


def audit(gold, aliases, child, qid, values):
    count = 0
    for alias in aliases:
        if alias == "main/E09":
            continue
        prior = gold[alias+("-child" if child else "")][qid]
        for metric, value in prior.items():
            if abs(values[metric]-float(value)) > 0.00000051:
                raise ValueError((alias,qid,metric,value,values[metric]))
        count += 1
    return count
