"""Rebuild the eight development panels from the saved CSV and JSON."""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set_theme(style="whitegrid",font_scale=.9)
except ImportError:
    plt.style.use("seaborn-v0_8-whitegrid")

root = Path("experiments/chunking/results")
dev = json.loads((root/"summary.json").read_text())["results"]["dev"]
sizes = json.loads((root/"sizes.json").read_text())
rows = list(csv.DictReader((root/"dev.csv").open()))
cats = {r["query_id"]:r["category"] for r in map(json.loads,Path("evaluation/datasets/chunking_dev.jsonl").read_text().splitlines())}
names = list(sizes)
labels = [s.replace("E10-","P").replace("section","§") for s in names]
fig, axes = plt.subplots(4,2,figsize=(15,18),layout="constrained")
fig.suptitle("BM25   /   80 вопросов dev   •   P = child–parent, § = раздел",fontsize=18)
for ax,k,title in zip(axes[0],["recall@5","complete@5"],["Полнота оснований @5","Все основания @5"]):
    values = [dev[n][k] for n in names]
    ax.barh(labels,values,color=["#11766b" if v==max(values) else "#35628b" for v in values])
    ax.invert_yaxis()
    ax.set(xlim=(0,1),title=title)
    for i,v in enumerate(values):
        ax.text(v-.01,i,f"{v:.3f}",ha="right",va="center",color="white",fontsize=9)
for ax,keys,x,title in [(axes[1,0],names[1:5],[128,256,512,1024],"Лимит токенов, fixed"),
                        (axes[1,1],["E01",*names[5:8]],[0,10,20,30],"Перекрытие окна 128, %")]:
    for k in ("complete@5","budget1024"):
        ax.plot(x,[dev[n][k] for n in keys],"o-",label=k)
    ax.set(xticks=x,ylim=(.7,1),title=title)
    ax.legend()
ax = axes[2,0]
for key in ("E00","E04","E06","E08","E10-128-1024"):
    ax.plot(["512","1024","2048","4096"],[dev[key]["budget"+str(b)] for b in (512,1024,2048,4096)],"o-",label=key)
ax.set(title="Все основания в бюджете, токены",ylim=(.7,1))
ax.legend(ncol=2)
ax = axes[2,1]
categories = sorted(set(cats.values()))
keys = ["E00","E01","E04","E06","E07","E08"]
grid = [[statistics.mean(float(r["complete@5"]) for r in rows if r["config"]==k and cats[r["query_id"]]==cat)
         for k in keys] for cat in categories]
ax.imshow(grid,aspect="auto",cmap="Blues",vmin=0,vmax=1)
ax.grid(False)
ax.set(xticks=range(len(keys)),xticklabels=keys,yticks=range(len(categories)),yticklabels=categories,title="Все основания @5 по категориям")
for i,line in enumerate(grid):
    for j,v in enumerate(line):
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>.55 else "black")
ax = axes[3,0]
ax.boxplot([sizes[n] for n in names],vert=False)
ax.set(yticks=range(1,len(names)+1),yticklabels=labels,title="Размер индексируемых фрагментов, токены")
ax = axes[3,1]
for k in ["E00","E01","E02","E04","E05-20","E06","E07","E08","E10-128-1024"]:
    x,y = dev[k]["cold_ms"],dev[k]["budget1024"]
    ax.scatter(x,y)
    ax.annotate(k,(x,y),xytext=(4,4),textcoords="offset points",fontsize=9)
ax.set(title="Полнота всех оснований при 1024 токенах",xlabel="Холодная загрузка корпуса, мс",ylim=(.76,.97))
ax.margins(x=.18)
fig.savefig(root/"development.png",dpi=105)
