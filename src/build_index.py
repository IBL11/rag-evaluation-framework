"""
Day 3, part 2: Turn every chunk into an embedding and store it in ChromaDB.

  chunks.jsonl --(embedding model)--> vectors --> ChromaDB (saved in data/index/)

The first run downloads the embedding model (about 130 MB) from Hugging Face.
Embedding all chunks on a laptop CPU takes roughly 10-20 minutes.

Run from the project folder:
  python src\\build_index.py
"""

import json
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
INDEX_DIR = "data/index"
COLLECTION = "space_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small (33M parameters), good quality, runs on CPU

# bge models work best when QUESTIONS (not chunks) start with this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def main():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(chunks)} chunks")

    # ---- 1. Embed ----
    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    start = time.time()
    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        normalize_embeddings=True,   # length 1 vectors, so cosine similarity = dot product
        show_progress_bar=True,
    )
    print(f"Embedded {len(chunks)} chunks in {time.time() - start:.0f}s. "
          f"Each embedding has {embeddings.shape[1]} numbers.")

    # ---- 2. Store in ChromaDB ----
    client = chromadb.PersistentClient(path=INDEX_DIR)
    try:
        client.delete_collection(COLLECTION)   # start fresh every time we rebuild
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    batch = 1000   # ChromaDB accepts a limited number of items per call
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=embeddings[i:i + batch].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{
                "doc_id": c["doc_id"],
                "title": c["title"],
                "section": c["section"],
                "revision_date": c["revision_date"],
                "is_old_revision": c["is_old_revision"],
            } for c in part],
        )
    print(f"Stored {collection.count()} chunks in ChromaDB at {INDEX_DIR}/")

    # ---- 3. Sanity check: does a simple question find sensible chunks? ----
    question = "When was Voyager 1 launched?"
    q_emb = model.encode([QUERY_PREFIX + question], normalize_embeddings=True)
    res = collection.query(query_embeddings=q_emb.tolist(), n_results=3)
    print(f'\nTest question: "{question}"')
    for rank, (cid, dist, text) in enumerate(
            zip(res["ids"][0], res["distances"][0], res["documents"][0]), 1):
        print(f"  {rank}. {cid}  similarity={1 - dist:.3f}")
        print(f"     {text[:160]}...")


if __name__ == "__main__":
    main()
