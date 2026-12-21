"""Optional secondary dense model. Dev only, same E5 boundaries and selection protocol."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.retrieval.matrix import P, HERE, snapshot, matrix
from experiments.retrieval.run import trial
from legal_assistant import RetrievalConfig

BGE = "BAAI/bge-m3"
REV = "5617a9f61b028005a4858fdac845db406aefb181"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(BGE, revision=REV, allow_patterns=["*.json","sentencepiece.bpe.model","pytorch_model.bin"])
        return
    from legal_assistant.retrievers.encoding import Encoder
    cfg = RetrievalConfig(mode="hybrid", model=BGE, revision=REV, batch_size=4)
    out = HERE/"bge"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        src, docs, hashes, splits = snapshot(tmp)
        configs, prior, manifest = matrix(hashes)
        manifest["protocol"] = dict(P,model=BGE,revision=REV)
        encoder = Encoder(cfg,Path(tmp)/"bge.sqlite")
        trial("dev",out,src,docs,splits,configs,prior,manifest,encoder,cfg)


if __name__=="__main__":
    main()
