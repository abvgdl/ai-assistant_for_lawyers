"""Export only aggregate metrics and timing, with no query or document fields."""
import csv
import json
from pathlib import Path


def export(root):
    dev = json.loads((root/"dev.json").read_text())
    with (root/"dev_summary.csv").open("w",newline="") as f:
        fields = ["cell","level","status",*dev["cells"]["main/E00/bm25"]["metrics"]]
        timings = [k for k in dev["cells"]["main/E00/bm25"] if k.endswith("_ms")]
        writer = csv.DictWriter(f,fieldnames=fields+timings,lineterminator="\n")
        writer.writeheader()
        for key, result in dev["cells"].items():
            for level, name in (("context","metrics"),("child","child")):
                if name not in result:
                    continue
                row = dict(result[name])
                if level=="context":
                    row.update({k:result[k] for k in timings})
                writer.writerow(dict(cell=key,level=level,status=result["status"],
                                     **{k:round(v,6) for k,v in row.items()}))
    perf = {k:v for k,v in dev.items() if k!="cells"}
    (root/"costs.json").write_text(json.dumps(perf,indent=2)+"\n")


if __name__=="__main__":
    export(Path(__file__).parent/"results")
