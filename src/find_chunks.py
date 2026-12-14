"""
Eval-set helper: find the chunks that contain the answer, so you can label gold_chunk_ids.

Searches the text of ALL chunks for every word you give (case ignored) and prints the matches.
This is plain text search, NOT the retriever, so it is a fair way to find the true answer chunks.

Run from the project folder:
  python src\\find_chunks.py Voyager launched 1977
  python src\\find_chunks.py Ingenuity flights --doc ingenuity        <- only doc_ids containing "ingenuity"
  python src\\find_chunks.py --show voyager_1_c000                     <- print one chunk in full
"""

import argparse
import json
from pathlib import Path

CHUNKS_FILE = Path("data/processed/chunks.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("words", nargs="*", help="every word must appear in the chunk")
    parser.add_argument("--doc", help="only chunks whose doc_id contains this text")
    parser.add_argument("--show", help="print this chunk_id in full")
    parser.add_argument("--max", type=int, default=15, help="most matches to print")
    args = parser.parse_args()

    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]

    if args.show:
        for c in chunks:
            if c["chunk_id"] == args.show:
                print(f"{c['chunk_id']}  (revision {c['revision_date']})\n\n{c['text']}")
                return
        print("No chunk with that id.")
        return

    words = [w.lower() for w in args.words]
    hits = [c for c in chunks
            if all(w in c["text"].lower() for w in words)
            and (not args.doc or args.doc.lower() in c["doc_id"])]

    print(f"{len(hits)} chunks contain all of: {', '.join(words)}\n")
    for c in hits[:args.max]:
        text = c["text"]
        pos = text.lower().find(words[-1]) if words else 0     # show text around the last word
        start = max(0, pos - 120)
        snippet = text[start:pos + 160].replace("\n", " ")
        old = " OLD" if c["is_old_revision"] else ""
        print(f"{c['chunk_id']}{old}\n   ...{snippet}...\n")
    if len(hits) > args.max:
        print(f"(+{len(hits) - args.max} more; add words or --doc to narrow it down)")


if __name__ == "__main__":
    main()
