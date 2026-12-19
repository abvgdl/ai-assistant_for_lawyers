"""Командная строка для локального поиска."""

from pathlib import Path

from legal_assistant.corpus import Corpus


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Локальный поиск BM25 без обращения к API")
    parser.add_argument("source", type=Path, help="Каталог документов или ZIP")
    parser.add_argument("query")
    parser.add_argument("--kind", choices=["company", "law"])
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    try:
        corpus = Corpus(args.source)
        print(json.dumps(corpus.search(args.query, args.limit, args.kind), ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
