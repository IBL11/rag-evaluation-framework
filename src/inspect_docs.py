"""
Day 2: Look at the documents before using them (data quality check).

Run from the project folder:
  python src\\inspect_docs.py
  python src\\inspect_docs.py "launch"      <- also search all documents for a word
"""

import json
import re
import sys
from pathlib import Path

DOCS_FILE = Path("data/raw/docs.jsonl")

with DOCS_FILE.open(encoding="utf-8") as f:
    docs = [json.loads(line) for line in f if line.strip()]

words = {d["doc_id"]: len(d["text"].split()) for d in docs}
total = sum(words.values())
old = [d for d in docs if d["is_old_revision"]]

# ---- 1. Overall numbers ----
print(f"Documents: {len(docs)}  (current: {len(docs) - len(old)}, old revisions: {len(old)})")
print(f"Total words: {total:,}   Average per document: {total // len(docs):,}")

# ---- 2. Shortest and longest (very short often means the cleaning broke) ----
ranked = sorted(words.items(), key=lambda kv: kv[1])
print("\nShortest 5:")
for doc_id, n in ranked[:5]:
    print(f"  {n:>7,}  {doc_id}")
print("Longest 5:")
for doc_id, n in ranked[-5:]:
    print(f"  {n:>7,}  {doc_id}")

too_short = [doc_id for doc_id, n in ranked if n < 300]
print("\nWARNING, under 300 words:", too_short if too_short else "none")

# ---- 3. Old vs current version: how different are they? ----
print("\nOld revision vs current version (word counts):")
by_id = {d["doc_id"]: d for d in docs}
for d in old:
    current_id = d["doc_id"].split("__rev")[0]
    cur = by_id.get(current_id)
    if cur:
        print(f"  {d['title'][:32]:<32} {d['revision_date']}: {words[d['doc_id']]:>6,}  ->  "
              f"{cur['revision_date']}: {words[current_id]:>6,}")

# ---- 4. Optional: search every document for a word ----
if len(sys.argv) > 1:
    term = sys.argv[1]
    print(f'\nSentences containing "{term}" (max 2 per document, first 10 documents):')
    shown = 0
    for d in docs:
        sentences = re.split(r"(?<=[.!?])\s+", d["text"])
        hits = [s for s in sentences if term.lower() in s.lower()][:2]
        if hits:
            print(f"\n  [{d['doc_id']}]")
            for s in hits:
                print("   -", s[:220])
            shown += 1
        if shown >= 10:
            break
