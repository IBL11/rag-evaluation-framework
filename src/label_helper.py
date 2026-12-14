"""
Eval-set helper: suggest gold chunks for each draft question, then build the final eval set.

Step 1  python src\\label_helper.py suggest
        (writes its report to notes\\suggestions.txt)
        For every question with an empty gold_chunk_ids list, searches all chunks for its
        "search" words (only in its "search_docs" documents) and fills in up to 3 matches
        per document. It prints every suggestion with a snippet.
        THESE ARE ONLY SUGGESTIONS. Read each one (python src\\find_chunks.py --show <id>)
        and delete from eval/eval_set_draft.jsonl the ids that do not really contain the answer.

Step 2  python src\\label_helper.py finalize
        Fills gold_doc_ids from your gold_chunk_ids, drops the helper fields,
        writes eval/eval_set.jsonl and checks it for mistakes.
"""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

DRAFT = Path("eval/eval_set_draft.jsonl")
FINAL = Path("eval/eval_set.jsonl")
CHUNKS_FILE = Path("data/processed/chunks.jsonl")
PER_DOC = 3
REPORT = Path("notes/suggestions.txt")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def suggest():
    REPORT.parent.mkdir(exist_ok=True)
    out = REPORT.open("w", encoding="utf-8")   # UTF-8 file, so Wikipedia symbols never crash it

    def say(text):
        out.write(text + "\n")
    rows = read_jsonl(DRAFT)
    chunks = read_jsonl(CHUNKS_FILE)
    for r in rows:
        if r["type"] == "unanswerable" or r["gold_chunk_ids"]:
            continue
        words = [w.lower() for w in r.get("search", [])]
        docs = set(r.get("search_docs", []))
        by_doc = defaultdict(list)
        for c in chunks:
            if c["doc_id"] in docs and all(w in c["text"].lower() for w in words):
                by_doc[c["doc_id"]].append(c)

        say(f"\n{r['id']} ({r['type']}) {r['question']}")
        if not by_doc:
            say("   NO MATCHES. Try other search words with find_chunks.py, or replace this question.")
        for doc in sorted(docs):
            found = by_doc.get(doc, [])
            if not found:
                say(f"   [{doc}] no matching chunk")
            for c in found[:PER_DOC]:
                r["gold_chunk_ids"].append(c["chunk_id"])
                pos = c["text"].lower().find(words[-1]) if words else 0
                snippet = c["text"][max(0, pos - 90):pos + 130].replace("\n", " ")
                say(f"   {c['chunk_id']}\n      ...{snippet}...")
            if len(found) > PER_DOC:
                say(f"   ({len(found) - PER_DOC} more matches in {doc} not added)")
    write_jsonl(DRAFT, rows)
    out.close()
    print(f"\nSuggestions saved into {DRAFT}.\nRead the report in {REPORT}, then delete the wrong ids from the draft.")


def finalize():
    chunk_doc = {c["chunk_id"]: c["doc_id"] for c in read_jsonl(CHUNKS_FILE)}
    final = []
    for r in read_jsonl(DRAFT):
        docs = []
        for cid in r["gold_chunk_ids"]:
            d = chunk_doc.get(cid)
            if d and d not in docs:
                docs.append(d)
        final.append({
            "id": r["id"],
            "type": r["type"],
            "question": r["question"],
            "gold_doc_ids": docs,
            "gold_chunk_ids": r["gold_chunk_ids"],
            "reference_answer": r["reference_answer"],
            "expected_behavior": r["expected_behavior"],
        })
    write_jsonl(FINAL, final)
    print(f"Wrote {len(final)} questions to {FINAL}\n")
    subprocess.run([sys.executable, str(Path(__file__).with_name("check_eval_set.py"))])


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("suggest", "finalize"):
        print("Usage: python src\\label_helper.py suggest   OR   python src\\label_helper.py finalize")
    elif sys.argv[1] == "suggest":
        suggest()
    else:
        finalize()
