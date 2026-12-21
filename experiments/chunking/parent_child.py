"""Parent-child ablation on development queries only."""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from evaluation.metrics import validate
from experiments.chunking.run import ROOT, SEED, TOKENIZER, ChunkingConfig, calculate, interval, measure

OUT = ROOT / "results" / "parent_child"


def variants():
    yield "E00", ChunkingConfig()
    yield "E08", ChunkingConfig("structural", 128, include_heading=True)
    for i, overlap in enumerate((0., .1, .2, .3), 10):
        yield f"E{i}", ChunkingConfig("parent_child", 128, child_overlap=overlap)
    units = ("article", "article", "article", "article", "clause", "adaptive", "clause", "adaptive")
    for i, parent in enumerate(units, 14):
        yield f"E{i}", ChunkingConfig("parent_child", 128, parent_unit=parent, parent_tokens=None,
                                     child_strategy="structural" if i >= 16 else "fixed",
                                     child_overlap=.2 if 17 <= i <= 19 else 0., include_heading=i >= 15)


def main():
    if os.getenv("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "experiments.chunking.parent_child"],
                  dict(os.environ, PYTHONHASHSEED="0"))
    raw = Path("evaluation/datasets/chunking_dev.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    report = dict(dev_sha256=hashlib.sha256(raw).hexdigest(), seed=SEED, tokenizer=TOKENIZER,
                  configs={}, results={})
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/"source"
        source.mkdir()
        for folder in ("data/rf", "examples/procurement"):
            shutil.copytree(folder, source/Path(folder).name)
        for key, cfg in variants():
            corpus, costs = measure(source, Path(tmp)/(key+".sqlite"), cfg)
            if key == "E00":
                docs = {corpus.ids[d.idx]:d.text for d in corpus.kb.docs}
                validate({"dev":rows}, docs)
                report["corpus"] = hashlib.sha256(json.dumps(docs, sort_keys=True).encode()).hexdigest()
            report["configs"][key] = asdict(cfg)
            pc = cfg.strategy == "parent_child"
            for expand in ([False, True] if pc else [False]):
                label = key+"-child" if pc and not expand else key
                results, means, _ = calculate(corpus, rows, expand)
                scores[label] = results
                if not expand:
                    means["index_bytes"] = costs["index_bytes"]
                report["results"][label] = means
                print(label, *(round(means[x], 4) for x in ("complete@5", "precision@5",
                      "budget512", "budget1024", "budget2048")), means.get("chunks", ""))
    for label, values in scores.items():
        ref = "E10-child" if label.endswith("-child") else "E10"
        for metric in ("complete@5", "budget1024"):
            report["results"][label][metric+"_ci_vs_"+ref] = interval(values, scores[ref], metric)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    with (OUT/"dev.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        keys = ["complete@5", "precision@5", "budget512", "budget1024", "budget2048", "budget4096"]
        writer.writerow(["config", "query_id", *keys])
        for k, values in scores.items():
            for q, row in values.items():
                writer.writerow([k, q, *(round(row[m], 6) for m in keys)])


if __name__ == "__main__":
    main()
