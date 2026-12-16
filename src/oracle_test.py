"""
Dec 16 (advanced challenge): does a failure come from RETRIEVAL or GENERATION?

The "oracle test": give the LLM the PERFECT context (the gold chunks from the
eval set) instead of what the retriever found, and judge the answer again.

  RAG answer wrong, oracle answer right  -> the retriever let it down
  RAG answer wrong, oracle answer wrong  -> the generator fails even with perfect context

Combined with "was a gold chunk in the retrieved top K?", every question gets a label:

  ok                      RAG answer correct and the right behaviour
  retrieval_failure       gold NOT in top K, and the oracle fixes it
  retrieval_noise         gold WAS in top K, but extra chunks confused the model (oracle fixes it)
  generation_failure      gold was in top K, and the model fails even with only gold chunks
  hallucination           unanswerable question, but the model answered instead of refusing

Needs results/judge_results.jsonl from eval_generation.py first.
Writes results/oracle_results.jsonl and results/attribution.jsonl and prints a summary.

Run from the project folder:
  python src\\oracle_test.py
  python src\\oracle_test.py --report
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from eval_generation import (JUDGE_FILE, JUDGE_MODEL, append_jsonl, call_llm, judge_one,
                             read_jsonl, scores)
from rag import LLM_MODEL, build_messages

EVAL_FILE = Path("eval/eval_set.jsonl")
CHUNKS_FILE = Path("data/processed/chunks.jsonl")
ORACLE_FILE = Path("results/oracle_results.jsonl")
ATTR_FILE = Path("results/attribution.jsonl")


def good(row):
    """Counts as a success only if fully correct AND the right behaviour for its type."""
    return row["correctness"] == 1.0 and row["behavior_ok"] == 1.0


def run_oracle(questions):
    chunks = {c["chunk_id"]: c for c in read_jsonl(CHUNKS_FILE)}
    done = {r["id"] for r in read_jsonl(ORACLE_FILE)}
    todo = [q for q in questions if q["gold_chunk_ids"] and q["id"] not in done]
    print(f"\nOracle run: {LLM_MODEL} with ONLY the gold chunks  ({len(done)} done, {len(todo)} to do)")
    for q in todo:
        gold = [chunks[cid] for cid in q["gold_chunk_ids"]]
        ans = call_llm(LLM_MODEL, build_messages(q["question"], gold))
        gen = {"answer": ans,
               "chunks": [{"chunk_id": c["chunk_id"], "revision_date": c["revision_date"],
                           "text": c["text"]} for c in gold]}
        verdict = judge_one(q, gen)
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "answer": ans, "verdict": verdict}
        row.update(scores(q, gen, verdict))
        append_jsonl(ORACLE_FILE, row)
        print(f"  {q['id']} oracle: correctness={row['correctness']}  behavior_ok={row['behavior_ok']:.0f}")


def attribute(rag_row, oracle_row):
    if good(rag_row):
        return "ok"
    if rag_row["type"] == "unanswerable":
        return "hallucination"
    if oracle_row is None:
        return "unknown"
    if good(oracle_row):
        return "retrieval_failure" if not rag_row["gold_in_top_k"] else "retrieval_noise"
    return "generation_failure"


def report():
    rag = {r["id"]: r for r in read_jsonl(JUDGE_FILE)}
    oracle = {r["id"]: r for r in read_jsonl(ORACLE_FILE)}
    if ATTR_FILE.exists():
        ATTR_FILE.unlink()
    labels = []
    for qid, r in sorted(rag.items()):
        o = oracle.get(qid)
        label = attribute(r, o)
        labels.append((r["type"], label))
        append_jsonl(ATTR_FILE, {
            "id": qid, "type": r["type"], "question": r["question"], "label": label,
            "gold_in_top_k": r["gold_in_top_k"],
            "rag_correctness": r["correctness"], "rag_behavior_ok": r["behavior_ok"],
            "oracle_correctness": o["correctness"] if o else None,
            "oracle_behavior_ok": o["behavior_ok"] if o else None,
            "rag_answer": r["answer"], "oracle_answer": o["answer"] if o else None})

    print(f"\nRAG vs oracle (same question, same model, judge = {JUDGE_MODEL})\n")
    print(f"{'type':<14}{'n':>4}{'RAG ok':>9}{'oracle ok':>11}")
    for t in ["ALL", "answerable", "partial", "conflicting"]:
        ids = [i for i, r in rag.items() if (t == "ALL" and r["type"] != "unanswerable") or r["type"] == t]
        ids = [i for i in ids if i in oracle]
        if not ids:
            continue
        rag_ok = sum(good(rag[i]) for i in ids) / len(ids)
        orc_ok = sum(good(oracle[i]) for i in ids) / len(ids)
        print(f"{t:<14}{len(ids):>4}{rag_ok:>9.2f}{orc_ok:>11.2f}")

    print("\nWhere do the failures come from?\n")
    counts = Counter(label for _, label in labels)
    for label in ["ok", "retrieval_failure", "retrieval_noise", "generation_failure", "hallucination", "unknown"]:
        if counts[label]:
            print(f"  {label:<20}{counts[label]:>3}")

    print("\nFailed questions:")
    for qid, r in sorted(rag.items()):
        label = attribute(r, oracle.get(qid))
        if label != "ok":
            print(f"  {qid} [{r['type']}] -> {label}  (gold_in_top_k={r['gold_in_top_k']})")
    print(f"\nDetails: {ATTR_FILE}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not JUDGE_FILE.exists():
        raise SystemExit("Run python src\\eval_generation.py first.")
    if not args.report:
        with EVAL_FILE.open(encoding="utf-8") as f:
            questions = [json.loads(line) for line in f if line.strip()]
        run_oracle(questions)
    report()


if __name__ == "__main__":
    main()
