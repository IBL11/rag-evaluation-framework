"""
Days 4 + 5: the complete RAG pipeline.

  question --> retrieve() --> top-K chunks --> build_messages() --> LLM --> answer with citations

Use it from the command line:
  python src\\rag.py "When was Voyager 1 launched?"
  python src\\rag.py "When was Voyager 1 launched?" --k 3

Or import it from other scripts (we do this in Week 2 and 3):
  from rag import retrieve, answer
"""

import argparse
import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_DIR = "data/index"
COLLECTION = "space_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"          # must be the SAME model build_index.py used
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")
DEFAULT_K = 5

SYSTEM_PROMPT = """You answer questions about space missions using ONLY the context passages provided.

Rules:
1. Use only facts from the context. Do not use your own knowledge.
2. After every fact, cite the passage it came from in square brackets, like [voyager_1_c003].
3. If the context does not contain the answer, reply exactly: "I don't know based on the provided documents."
4. If the context answers only part of the question, answer that part and say clearly which part is not covered.
5. If passages disagree (for example an older and a newer revision), give both values with their revision dates and say that the sources conflict. Do not silently pick one.
6. Keep the answer short: at most 4 sentences."""

# Loaded once, the first time they are needed (loading the model takes a few seconds)
_model = None
_collection = None
_client = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        _collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION)
    return _collection


def _get_llm():
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


# ---- Step 6 + 7 in the diagram: embed the question and find the closest chunks ----

def retrieve(question, k=DEFAULT_K):
    """Return the k chunks most similar to the question, best first."""
    q_emb = _get_model().encode([QUERY_PREFIX + question], normalize_embeddings=True)
    res = _get_collection().query(query_embeddings=q_emb.tolist(), n_results=k)
    chunks = []
    for rank, (cid, dist, text, meta) in enumerate(zip(
            res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0]), 1):
        chunks.append({
            "rank": rank,
            "chunk_id": cid,
            "doc_id": meta["doc_id"],
            "revision_date": meta["revision_date"],
            "is_old_revision": meta["is_old_revision"],
            "score": round(1 - dist, 4),      # cosine similarity: higher = closer
            "text": text,
        })
    return chunks


# ---- Step 8: put the chunks and the question into the prompt ----

def build_messages(question, chunks):
    context = "\n\n".join(
        f"[{c['chunk_id']}] (revision date: {c['revision_date']})\n{c['text']}" for c in chunks
    )
    user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---- Step 9 + 10: ask the LLM (this is your hello_llm.py, grown up) ----

def generate(question, chunks):
    response = _get_llm().chat.completions.create(
        model=LLM_MODEL,
        messages=build_messages(question, chunks),
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def answer(question, k=DEFAULT_K):
    """The whole RAG pipeline. Returns the answer AND the chunks it was based on,
    because the evaluation needs both."""
    chunks = retrieve(question, k)
    return {"question": question, "answer": generate(question, chunks), "chunks": chunks, "model": LLM_MODEL}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the RAG system a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="how many chunks to retrieve")
    args = parser.parse_args()

    result = answer(args.question, args.k)
    print(f"\nQuestion: {result['question']}\n")
    print("Retrieved chunks:")
    for c in result["chunks"]:
        old = "  (OLD revision)" if c["is_old_revision"] else ""
        print(f"  {c['rank']}. {c['chunk_id']:<40} score={c['score']:.3f}{old}")
    print(f"\nAnswer ({result['model']}):\n{result['answer']}\n")
