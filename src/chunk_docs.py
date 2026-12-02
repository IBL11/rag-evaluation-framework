"""
Day 3, part 1: Cut each document into chunks (small passages).

Strategy ("section-aware, sentence-based chunking"):
  1. Split the document at its "## Heading" lines into sections
  2. Split each section into sentences
  3. Pack sentences into chunks of about CHUNK_WORDS words, never cutting a sentence in half
  4. Repeat the last OVERLAP_WORDS words of a chunk at the start of the next one,
     so a fact sitting on a boundary still appears whole in at least one chunk

Run from the project folder:
  python src\\chunk_docs.py
"""

import json
import re
from pathlib import Path

DOCS_FILE = Path("data/raw/docs.jsonl")
CHUNKS_FILE = Path("data/processed/chunks.jsonl")

CHUNK_WORDS = 250    # target size. About 330 tokens: fits the embedding model's 512-token limit
OVERLAP_WORDS = 40   # words repeated between neighbouring chunks
MIN_WORDS = 30       # sections shorter than this get merged into the next chunk instead of standing alone


def split_sections(text):
    """Return a list of (section_name, section_text). Text before the first heading is the 'Introduction'."""
    sections, name, buf = [], "Introduction", []
    for line in text.split("\n"):
        if line.startswith("## "):
            if buf:
                sections.append((name, " ".join(buf)))
            name, buf = line[3:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if buf:
        sections.append((name, " ".join(buf)))
    return sections


def split_sentences(text):
    # Simple rule: a sentence ends with . ! or ? followed by a space and a capital letter or digit.
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text) if s.strip()]


def chunk_section(sentences):
    """Pack sentences into overlapping chunks of about CHUNK_WORDS words."""
    chunks, current = [], []
    for sent in sentences:
        current.append(sent)
        if sum(len(s.split()) for s in current) >= CHUNK_WORDS:
            chunks.append(" ".join(current))
            # start the next chunk with the last few sentences (the overlap)
            overlap, n = [], 0
            for s in reversed(current):
                if n >= OVERLAP_WORDS:
                    break
                overlap.insert(0, s)
                n += len(s.split())
            current = overlap if len(overlap) < len(current) else []
    if current:
        leftover = " ".join(current)
        # don't keep a tiny tail that is only overlap; glue it to the previous chunk instead
        if chunks and len(leftover.split()) < MIN_WORDS:
            chunks[-1] += " " + leftover
        else:
            chunks.append(leftover)
    return chunks


def chunk_document(doc):
    out = []
    pending_name, pending_text = None, ""
    for name, text in split_sections(doc["text"]):
        # merge very short sections (like a one-line "Background") into the next one,
        # keeping the next section's name because it holds most of the text
        if pending_text:
            text = pending_text + " " + text
            pending_name, pending_text = None, ""
        if len(text.split()) < MIN_WORDS:
            pending_name, pending_text = name, text
            continue
        for piece in chunk_section(split_sentences(text)):
            out.append((name, piece))
    if pending_text:
        out.append((pending_name, pending_text))

    chunks = []
    for i, (section, piece) in enumerate(out):
        chunks.append({
            "chunk_id": f"{doc['doc_id']}_c{i:03d}",
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "section": section,
            "revision_date": doc["revision_date"],
            "is_old_revision": doc["is_old_revision"],
            "n_words": len(piece.split()),
            # The title and section go in front of the text: "Voyager 1 > Launch: ...".
            # Without this, a chunk saying "It was launched in 1977" doesn't say WHAT was launched.
            "text": f"{doc['title']} > {section}: {piece}",
        })
    return chunks


def main():
    with DOCS_FILE.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = sorted(c["n_words"] for c in all_chunks)
    print(f"{len(docs)} documents -> {len(all_chunks)} chunks saved to {CHUNKS_FILE}")
    print(f"Words per chunk: min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print("\nExample chunk:")
    example = all_chunks[len(all_chunks) // 3]
    print(f"  id: {example['chunk_id']}  ({example['n_words']} words)")
    print(f"  {example['text'][:500]}...")


if __name__ == "__main__":
    main()
