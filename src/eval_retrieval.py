"""
Week 2: score the RETRIEVER against the gold labels in eval/eval_set.jsonl.

For every question that has gold chunks (all types except "unanswerable"),
retrieves the top 10 chunks once and computes, for K = 1, 3, 5, 10:

  Precision@K  = gold chunks in the top K / K
  Recall@K     = gold chunks in the top K / number of gold chunks
  Hit@K        = 1 if ANY gold document is in the top K, else 0   ("relevant document retrieval")
  MRR          = 1 / rank of the first gold chunk in the top 10 (0 if none), averaged

Unanswerable questions have no gold chunks, so they are left out of these metrics,
but their top similarity score is reported: it should be LOW.

Writes results/retrieval_results.jsonl (one line per question) and prints a summary.

Run from the project folder:
  python src\\eval_retrieval.py
"""

import json
from collections import defaultdict
from pathlib import Path

from rag import retrieve

EVAL_FILE = Path("eval/eval_set.jsonl")
OUT_FILE = Path("results/retrieval_results.jsonl")
KS = [1, 3, 5, 10]
MAX_K = max(KS)
TYPES = ["answerable", "partial", "conflicting"]


def score(retrieved, gold_chunks, gold_docs):
    ids = [c["chunk_id"] for c in retrieved]
    docs = [c["doc_id"] for c in retrieved]
    row = {}
    for k in KS:
        found = sum(1 for cid in ids[:k] if cid in gold_chunks)
        row[f"precision@{k}"] = found / k
        row[f"recall@{k}"] = found / len(gold_chunks)
        row[f"hit@{k}"] = 1.0 if any(d in gold_docs for d in docs[:k]) else 0.0
    first = next((i for i, cid in enumerate(ids, 1) if cid in gold_chunks), None)
    row["first_gold_rank"] = first
    row["rr"] = 1 / first if first else 0.0
    return row


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    with EVAL_FILE.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    results = []
    for q in questions:
        retrieved = retrieve(q["question"], MAX_K)
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "retrieved": [c["chunk_id"] for c in retrieved],
               "scores": [c["score"] for c in retrieved],
               "top_score": retrieved[0]["score"] if retrieved else None}
        if q["gold_chunk_ids"]:
            row.update(score(retrieved, set(q["gold_chunk_ids"]), set(q["gold_doc_ids"])))
        results.append(row)
        print(f"  {q['id']} done")

    OUT_FILE.parent.mkdir(exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    scored = [r for r in results if "rr" in r]
    groups = {"ALL (with gold)": scored}
    for t in TYPES:
        groups[t] = [r for r in scored if r["type"] == t]

    print(f"\nRetrieval results ({len(scored)} questions with gold chunks)\n")
    header = f"{'group':<17}{'n':>3}" + "".join(f"{'P@' + str(k):>7}" for k in KS) \
        + "".join(f"{'R@' + str(k):>7}" for k in KS) + "".join(f"{'Hit@' + str(k):>7}" for k in KS) + f"{'MRR':>7}"
    print(header)
    print("-" * len(header))
    for name, rows in groups.items():
        if not rows:
            continue
        line = f"{name:<17}{len(rows):>3}"
        line += "".join(f"{mean([r[f'precision@{k}'] for r in rows]):>7.2f}" for k in KS)
        line += "".join(f"{mean([r[f'recall@{k}'] for r in rows]):>7.2f}" for k in KS)
        line += "".join(f"{mean([r[f'hit@{k}'] for r in rows]):>7.2f}" for k in KS)
        line += f"{mean([r['rr'] for r in rows]):>7.2f}"
        print(line)

    # How confident was the retriever? Unanswerable questions should have LOWER top scores.
    print("\nAverage similarity of the #1 chunk, by question type:")
    by_type = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r["top_score"])
    for t, s in by_type.items():
        print(f"  {t:<13} {mean(s):.3f}  (n={len(s)})")

    misses = [r for r in scored if r["first_gold_rank"] is None]
    print(f"\nQuestions with NO gold chunk in the top {MAX_K}: "
          + (", ".join(r["id"] for r in misses) if misses else "none"))
    print(f"\nPer-question details saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
