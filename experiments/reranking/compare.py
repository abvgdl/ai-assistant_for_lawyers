"""Report paired changes by question type from saved benchmark outputs."""
import json
from pathlib import Path
from statistics import mean

from experiments.reranking.cases import TYPES


def report(rows):
    for mode in ("bm25", "hybrid"):
        pool = [r for r in rows if r["mode"] == mode]
        for row in pool:
            if any(sorted(order) != sorted(row["orders"]["base"]) for order in row["orders"].values()):
                raise ValueError(row["id"])
            if len({m["pool_complete"] for m in row["metrics"].values()}) != 1:
                raise ValueError(row["id"])
        print(mode, "type n pool base ce blend ce_wins ce_losses")
        for kind in (*TYPES, "all"):
            group = [r["metrics"] for r in pool if kind in (r["kind"], "all")]
            diff = [m["ce"]["budget1024"] - m["base"]["budget1024"] for m in group]
            print(kind, len(group), sum(m["base"]["pool_complete"] for m in group),
                  *(sum(m[key]["budget1024"] for m in group) for key in ("base", "ce", "blend")),
                  diff.count(1), diff.count(-1))
        for key in ("base", "ce", "blend"):
            print(key, "MRR@5", round(mean(r["metrics"][key]["mrr@5"] for r in pool), 4))


if __name__ == "__main__":
    for split in ("dev", "test"):
        print(split)
        report(json.loads((Path(__file__).parent/"results"/(split+".json")).read_text()))
