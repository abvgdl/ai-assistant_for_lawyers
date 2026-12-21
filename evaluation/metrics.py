"""Score unions of original tokens. A token identity includes its source document."""
import math
import re
from difflib import SequenceMatcher

from legal_assistant.chunking import TOKEN

BUDGETS = (512, 1024, 2048, 4096)


def validate(splits, docs):
    questions, ids, owners = [], set(), {}
    for split, rows in splits.items():
        for row in rows:
            q = " ".join(re.findall(r"\w+", row["question"].lower()))
            if not q or row["query_id"] in ids or not row["gold_evidence"]:
                raise ValueError(row["query_id"])
            if any(SequenceMatcher(None, q, old).ratio() > .88 for old in questions):
                raise ValueError("Near duplicate: " + q)
            questions.append(q)
            ids.add(row["query_id"])
            for e in row["gold_evidence"]:
                doc, a, b = e["doc_id"], e["start"], e["end"]
                if owners.setdefault(doc, split) != split:
                    raise ValueError("Shared document: " + doc)
                if not 0 <= a < b <= len(docs[doc]) or docs[doc][a:b] != e["quote"] or not e["quote"].strip():
                    raise ValueError("Invalid source span: " + row["query_id"])


def positions(text, doc, a, b):
    return [(doc, m.start()) for m in TOKEN.finditer(text, a, b)]


def evaluate(gold, hits):
    """Gold is a list of token sets. Hits are ordered lists of source token IDs."""
    relevant = set.union(*gold)
    seen, found, scores = set(), {}, {}
    for rank in range(1, 11):
        if rank <= len(hits):
            seen.update(hits[rank-1])
        for i, evidence in enumerate(gold):
            if evidence <= seen:
                found.setdefault(i, rank)
        if rank in (1, 3, 5, 10):
            scores[f"recall@{rank}"] = len(found)/len(gold)
            scores[f"complete@{rank}"] = int(len(found) == len(gold))
            scores[f"coverage@{rank}"] = len(seen & relevant)/len(relevant)
            scores[f"precision@{rank}"] = len(seen & relevant)/max(1, len(seen))
        if rank in (5, 10):
            scores[f"mrr@{rank}"] = 1/min(found.values()) if found else 0
            scores[f"ndcg@{rank}"] = sum(1/math.log2(r+1) for r in found.values())/len(gold)
    packed = list(dict.fromkeys(p for hit in hits for p in hit))
    for budget in BUDGETS:
        context = set(packed[:budget])
        scores[f"budget{budget}"] = int(relevant <= context)
        scores[f"coverage{budget}"] = len(context & relevant)/len(relevant)
        scores[f"precision{budget}"] = len(context & relevant)/max(1, len(context))
    return scores
