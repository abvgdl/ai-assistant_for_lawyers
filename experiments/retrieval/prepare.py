"""Download model files only. No project texts are used by this command."""
import json
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    folder = snapshot_download(protocol["model"], revision=protocol["revision"],
                               allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"])
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(folder, device="cpu", local_files_only=True)
    print(encoder.max_seq_length, encoder.get_sentence_embedding_dimension())


if __name__ == "__main__":
    main()
