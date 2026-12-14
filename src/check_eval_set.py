"""
Eval-set helper: check eval/eval_set.jsonl for mistakes before using it.

Catches: broken JSON lines, missing fields, unknown question types, duplicate ids,
gold chunk ids that don't exist, gold chunks that don't belong to a gold doc,
and unanswerable questions that wrongly have gold chunks.

Run from the project folder:
  python src\\check_eval_set.py
"""

import json
from collections import Counter
from pathlib import Path

EVAL_FILE = Path("eval/eval_set.jsonl")
CHUNKS_FILE = Path("data/processed/chunks.jsonl")

TYPES = {"answerable", "partial", "unanswerable", "conflicting"}
FIELDS = ["id", "type", "question", "gold_doc_ids", "gold_chunk_ids", "reference_answer", "expected_behavior"]
TARGET = {"answerable": 12, "partial": 7, "unanswerable": 6, "conflicting": 4}


def main():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunk_doc = {c["chunk_id"]: c["doc_id"] for c in (json.loads(l) for l in f if l.strip())}

    rows, problems = [], []
    with EVAL_FILE.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append((n, json.loads(line)))
            except json.JSONDecodeError as e:
                problems.append(f"line {n}: not valid JSON ({e.msg}). Check quotes and commas.")

    ids = Counter(r.get("id") for _, r in rows)
    for n, r in rows:
        where = f"line {n} ({r.get('id', '?')})"
        for field in FIELDS:
            if field not in r:
                problems.append(f"{where}: missing field '{field}'")
        if r.get("type") not in TYPES:
            problems.append(f"{where}: type must be one of {sorted(TYPES)}")
        if ids[r.get("id")] > 1:
            problems.append(f"{where}: id used more than once")
        gold_docs = set(r.get("gold_doc_ids", []))
        for cid in r.get("gold_chunk_ids", []):
            if cid not in chunk_doc:
                problems.append(f"{where}: chunk '{cid}' does not exist")
            elif chunk_doc[cid] not in gold_docs:
                problems.append(f"{where}: chunk '{cid}' is from '{chunk_doc[cid]}', which is not in gold_doc_ids")
        if r.get("type") == "unanswerable" and (r.get("gold_chunk_ids") or gold_docs):
            problems.append(f"{where}: unanswerable questions must have empty gold lists")
        if r.get("type") in ("answerable", "partial", "conflicting") and not r.get("gold_chunk_ids"):
            problems.append(f"{where}: needs at least one gold chunk")
        if r.get("type") == "conflicting" and len(gold_docs) < 2:
            problems.append(f"{where}: conflicting questions need gold chunks from at least 2 documents")

    counts = Counter(r.get("type") for _, r in rows)
    print(f"{len(rows)} questions")
    for t in ["answerable", "partial", "unanswerable", "conflicting"]:
        print(f"  {t:<13} {counts[t]:>3} / {TARGET[t]}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
    else:
        print("\nNo problems found.")


if __name__ == "__main__":
    main()

