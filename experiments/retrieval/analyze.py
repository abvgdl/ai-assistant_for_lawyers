"""Paired document-cluster bootstrap, interaction contrasts and B1024 heatmap."""
import csv
import gzip
import json
import random
import statistics
from pathlib import Path

from .matrix import HERE, P
from .run import percentile, dump

OUT = HERE/"results"


def groups(rows):
    families = []
    for q in rows:
        docs = {e["doc_id"] for e in q["gold_evidence"]}
        ids = [q["query_id"]]
        untouched = []
        for old, keys in families:
            if docs & old:
                docs.update(old)
                ids.extend(keys)
            else:
                untouched.append((old,keys))
        families = untouched+[(docs,ids)]
    return [ids for _,ids in families]


def paired(clusters, results, weights):
    rng = random.Random(P["bootstrap"]["seed"])
    delta = {qid:sum(w*int(results[k][qid]["budget1024"]) for k,w in weights)
             for group in clusters for qid in group}
    sums = [(sum(delta[q] for q in group),len(group)) for group in clusters]
    means = []
    for _ in range(P["bootstrap"]["draws"]):
        x,n = zip(*rng.choices(sums,k=len(sums)))
        means.append(100*sum(x)/sum(n))
    return [round(100*statistics.mean(delta.values()),3),
            *(round(percentile(means,p),3) for p in (.025,.975))]


def load(split):
    results = {}
    with gzip.open(OUT/(split+".csv.gz"),"rt") as f:
        for r in csv.DictReader(f):
            if r["level"]=="context":
                results.setdefault(r["cell"],{})[r["qid"]] = r
    queries = list(map(json.loads,Path(f"evaluation/datasets/chunking_{split}.jsonl").read_text().splitlines()))
    meta = json.loads((OUT/(split+".json")).read_text())
    for key,cell in meta["cells"].items():
        assert len(results[key])==len(queries)
        for metric, value in cell["metrics"].items():
            assert abs(statistics.mean(float(r[metric]) for r in results[key].values())-value)<1e-6
    return results, queries


def heatmap(table):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="790" height="1000" viewBox="0 0 790 1000">',
           '<rect width="100%" height="100%" fill="#f6f8fc"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#192c47">',
           '<text x="24" y="35" font-size="21" font-weight="bold">Все основания в 1024 токенах · dev</text>',
           '<text x="24" y="63" font-size="14">Вопросы из 80. В скобках — разница с BM25 в процентных пунктах.</text>']
    for x,title in zip([24,265,430,625],["Чанкинг","BM25","Dense","Hybrid"]):
        svg.append(f'<text x="{x}" y="96" font-size="16" font-weight="bold">{title}</text>')
    for i,(key,vals) in enumerate(table.items()):
        y = 108+32*i
        svg.append(f'<text x="24" y="{y+20}" font-size="14">{key}</text>')
        for j,v in enumerate(vals):
            x = 202+187*j
            z = min(1,max(0,(v-45)/35))
            color = "rgb("+",".join(str(round(a+(b-a)*z)) for a,b in zip((231,240,250),(12,88,101)))+")"
            ink = "white" if z>.55 else "#142740"
            label = str(v) if not j else f"{v} ({(v-vals[0])*1.25:+.2f})"
            svg.extend([f'<rect x="{x}" y="{y}" width="184" height="29" rx="3" fill="{color}"/>',
                        f'<text x="{x+92}" y="{y+20}" text-anchor="middle" font-size="15" fill="{ink}">{label}</text>'])
    (OUT/"heatmap.svg").write_text("\n".join(svg+["</g></svg>"])+"\n")


def main():
    lock = json.loads((OUT/"finalists.json").read_text())
    winners = {m:v.rsplit("/",1)[0] for m,v in lock["winners"].items()}
    baseline = winners["bm25"]
    report = {}
    for split in ("dev","test"):
        data, rows = load(split)
        clusters = groups(rows)
        summary = {"clusters":len(clusters)}
        for mode in ("dense","hybrid"):
            a,b = winners[mode],baseline
            pairs = [(a+"/"+mode,1),(b+"/"+mode,-1)]
            summary[mode] = paired(clusters,data,pairs)
            if split=="dev":
                pairs.extend([(a+"/bm25",-1),(b+"/bm25",1)])
                summary[mode+"_interaction"] = paired(clusters,data,pairs)
        report[split] = summary
        if split=="test":
            continue
        table = {}
        for k in json.loads((OUT/"manifest.json").read_text())["configs"]:
            table[k] = [sum(int(r["budget1024"]) for r in data[k+"/"+m].values()) for m in P["modes"]]
        heatmap(table)
        with (OUT/"delta.csv").open("w",newline="") as f:
            writer = csv.writer(f,lineterminator="\n")
            writer.writerow(["id","bm25","dense","hybrid","dense_pp","hybrid_pp"])
            for key,(s,d,h) in table.items():
                writer.writerow([key,s,d,h,1.25*(d-s),1.25*(h-s)])
        for mode in ("dense","hybrid"):
            inversions = []
            for a,vals in table.items():
                for b,other in table.items():
                    j = P["modes"].index(mode)
                    if vals[0]<other[0] and vals[j]>other[j]:
                        inversions.append((vals[j]-other[j]+other[0]-vals[0],a,b))
            summary[mode+"_inversions"] = len(inversions)
            if inversions:
                _,a,b = max(inversions)
                summary[mode+"_largest"] = [a,b,paired(clusters,data,[
                    (a+"/"+mode,1),(b+"/"+mode,-1),(a+"/bm25",-1),(b+"/bm25",1)])]
    dump(OUT/"contrasts.json",report)


if __name__=="__main__":
    main()
