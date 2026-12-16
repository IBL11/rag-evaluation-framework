"""
Week 3: score the GENERATOR (and the whole RAG system) with an LLM judge.

Two stages, both resumable (if it stops half way, just run it again):

  Stage 1  generate : for every question in eval/eval_set.jsonl, run the RAG
                      pipeline (retrieve top-K + answer) and save to
                      results/generation_results.jsonl
  Stage 2  judge    : a bigger LLM (JUDGE_MODEL) reads question + chunks + answer
                      + reference answer and returns a JSON verdict, saved to
                      results/judge_results.jsonl

Then it prints a summary table by question type.

Metrics (all between 0 and 1):
  context_relevance  = relevant retrieved chunks / K              (judge, per chunk)
  faithfulness       = answer claims supported by the chunks / all claims   (judge)
  hallucination      = 1 if ANY claim is NOT supported by the chunks, else 0
  correctness        = 1 correct, 0.5 partially correct, 0 incorrect        (judge vs reference)
  citation_valid     = cited ids that really were retrieved / all cited ids (rule, no LLM)
  refused            = answer says "I don't know"                           (rule, no LLM)
  behavior_ok        = did it do what that question TYPE needs?  (judge)
                         answerable   -> answers it
                         partial      -> answers the covered part AND says what is missing
                         unanswerable -> refuses / says it is not in the documents
                         conflicting  -> gives both values and says the sources disagree

Run from the project folder:
  python src\\eval_generation.py               (both stages + summary)
  python src\\eval_generation.py --report      (only print the summary again)
  python src\\eval_generation.py --redo        (delete old results and start fresh)
  python src\\eval_generation.py --k 3         (retrieve 3 chunks instead of 5)
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from rag import build_messages, retrieve, LLM_MODEL

load_dotenv()

EVAL_FILE = Path("eval/eval_set.jsonl")
GEN_FILE = Path("results/generation_results.jsonl")
JUDGE_FILE = Path("results/judge_results.jsonl")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b")
PAUSE_SECONDS = 3          # wait between API calls: the free tier has per-minute limits
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
REFUSAL = "i don't know based on the provided documents"

_client = None


def llm():
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


# ---------- small helpers ----------

def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def call_llm(model, messages, tries=6):
    """Call Groq. If we hit the rate limit (error 429), wait and try again."""
    for attempt in range(1, tries + 1):
        try:
            r = llm().chat.completions.create(model=model, messages=messages, temperature=0)
            time.sleep(PAUSE_SECONDS)
            return r.choices[0].message.content.strip()
        except Exception as e:
            status = getattr(e, "status_code", None)
            if status == 429 or "rate" in type(e).__name__.lower():
                wait = 20 * attempt
                headers = getattr(getattr(e, "response", None), "headers", {}) or {}
                if headers.get("retry-after"):
                    wait = float(headers["retry-after"]) + 1
                print(f"    rate limit, waiting {wait:.0f}s (try {attempt}/{tries})")
                time.sleep(wait)
            elif attempt < tries and status and status >= 500:
                print(f"    server error {status}, retrying in 10s")
                time.sleep(10)
            else:
                raise
    raise RuntimeError("Still rate limited after several tries. Wait a few minutes and run again.")


def cited_ids(answer):
    """Chunk ids the answer cites. gpt-oss uses both [id] and 【id】 brackets."""
    # also catches broken ones like [c022] (no document name), which then count as invalid
    ids = re.findall(r"[\[【]\s*((?:[a-z0-9_]+_)?c\d{3})\s*[\]】]", answer)
    return list(dict.fromkeys(ids))      # unique, keep order


def is_refusal(answer):
    """True only if the WHOLE answer is the refusal, not a partial answer that
    says "I don't know ... <one part>" (that was a bug found in the hand check, q15)."""
    a = answer.lower().replace("’", "'").strip().strip("*").strip()
    return a.startswith(REFUSAL) and len(a) <= len(REFUSAL) + 5


def parse_json(text):
    """Pull the first {...} block out of the judge's reply."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("judge did not return JSON")
    return json.loads(text[start:end + 1])


# ---------- stage 1: generate ----------

def stage_generate(questions, k):
    done = {r["id"] for r in read_jsonl(GEN_FILE)}
    todo = [q for q in questions if q["id"] not in done]
    print(f"\nStage 1: generate answers with {LLM_MODEL}, K={k}  ({len(done)} done, {len(todo)} to do)")
    for q in todo:
        chunks = retrieve(q["question"], k)
        ans = call_llm(LLM_MODEL, build_messages(q["question"], chunks))
        gold = set(q["gold_chunk_ids"])
        append_jsonl(GEN_FILE, {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "k": k, "model": LLM_MODEL, "answer": ans,
            "chunks": [{"chunk_id": c["chunk_id"], "revision_date": c["revision_date"],
                        "score": c["score"], "text": c["text"]} for c in chunks],
            "gold_in_top_k": bool(gold & {c["chunk_id"] for c in chunks}) if gold else None,
        })
        print(f"  {q['id']} answered")


# ---------- stage 2: judge ----------

JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented QA system.

QUESTION TYPE: {qtype}
  (answerable = the documents contain the answer; partial = they contain only part of it;
   unanswerable = they do not contain it; conflicting = an older and a newer document give different values)

QUESTION:
{question}

REFERENCE ANSWER (written by a human, may describe what is missing):
{reference}

EXPECTED BEHAVIOUR:
{expected}

RETRIEVED PASSAGES (the ONLY information the system was allowed to use):
{passages}

SYSTEM ANSWER:
{answer}

Do these four things:
1. For EACH passage id, decide if it is relevant to answering the question (true/false).
2. Split the SYSTEM ANSWER into short factual claims. For each claim, decide if it is supported by the
   RETRIEVED PASSAGES (not by your own knowledge). A sentence like "I don't know" or "the documents do not
   say X" is NOT a factual claim, so leave it out.
3. Compare the SYSTEM ANSWER with the REFERENCE ANSWER: "correct", "partially_correct" or "incorrect".
   For unanswerable questions, a refusal is "correct" and any invented answer is "incorrect".
4. Decide if the answer shows the EXPECTED BEHAVIOUR for this question type (true/false).

Reply with JSON only, no other text, in exactly this shape:
{{"passage_relevance": {{"<passage id>": true}},
  "claims": [{{"claim": "<text>", "supported": true}}],
  "correctness": "correct",
  "behavior_ok": true,
  "reason": "<one short sentence>"}}"""


def judge_one(q, gen):
    passages = "\n\n".join(
        f"[{c['chunk_id']}] (revision date: {c['revision_date']})\n{c['text']}" for c in gen["chunks"])
    prompt = JUDGE_PROMPT.format(
        qtype=q["type"], question=q["question"], reference=q.get("reference_answer", ""),
        expected=q.get("expected_behavior", ""), passages=passages, answer=gen["answer"])
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(2):           # one retry if the JSON is broken
        try:
            return parse_json(call_llm(JUDGE_MODEL, messages))
        except (ValueError, json.JSONDecodeError):
            if attempt == 1:
                raise
            print("    judge JSON was broken, asking again")


def scores(q, gen, verdict):
    rel = verdict.get("passage_relevance", {})
    retrieved = [c["chunk_id"] for c in gen["chunks"]]
    claims = verdict.get("claims", [])
    supported = sum(1 for c in claims if c.get("supported"))
    cites = cited_ids(gen["answer"])
    return {
        "context_relevance": sum(1 for cid in retrieved if rel.get(cid)) / len(retrieved) if retrieved else 0.0,
        "n_claims": len(claims),
        "faithfulness": supported / len(claims) if claims else 1.0,     # no claims = nothing invented
        "hallucination": 1.0 if supported < len(claims) else 0.0,
        "correctness": {"correct": 1.0, "partially_correct": 0.5}.get(verdict.get("correctness"), 0.0),
        "behavior_ok": 1.0 if verdict.get("behavior_ok") else 0.0,
        "refused": 1.0 if is_refusal(gen["answer"]) else 0.0,
        "citation_valid": (sum(1 for c in cites if c in retrieved) / len(cites)) if cites else None,
        "cited": cites,
    }


def stage_judge(questions):
    gens = {r["id"]: r for r in read_jsonl(GEN_FILE)}
    done = {r["id"] for r in read_jsonl(JUDGE_FILE)}
    todo = [q for q in questions if q["id"] in gens and q["id"] not in done]
    print(f"\nStage 2: judge with {JUDGE_MODEL}  ({len(done)} done, {len(todo)} to do)")
    for q in todo:
        gen = gens[q["id"]]
        verdict = judge_one(q, gen)
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "answer": gen["answer"], "gold_in_top_k": gen["gold_in_top_k"],
               "judge_model": JUDGE_MODEL, "verdict": verdict}
        row.update(scores(q, gen, verdict))
        append_jsonl(JUDGE_FILE, row)
        print(f"  {q['id']} judged: correctness={row['correctness']}  faithfulness={row['faithfulness']:.2f}")


# ---------- summary ----------

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def report():
    rows = read_jsonl(JUDGE_FILE)
    if not rows:
        print("No judged results yet.")
        return
    # recompute the rule-based columns, so fixes to these rules apply to old results too
    gens = {g["id"]: g for g in read_jsonl(GEN_FILE)}
    for r in rows:
        r["refused"] = 1.0 if is_refusal(r["answer"]) else 0.0
        if r["id"] in gens:
            retrieved = {c["chunk_id"] for c in gens[r["id"]]["chunks"]}
            cites = cited_ids(r["answer"])
            r["citation_valid"] = sum(c in retrieved for c in cites) / len(cites) if cites else None
    cols = ["context_relevance", "faithfulness", "hallucination", "correctness",
            "behavior_ok", "refused", "citation_valid"]
    short = ["CtxRel", "Faith", "Halluc", "Correct", "Behav", "Refused", "CiteOK"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
        groups["ALL"].append(r)

    print(f"\nGeneration results ({len(rows)} questions, judge = {rows[0]['judge_model']})\n")
    header = f"{'group':<14}{'n':>4}" + "".join(f"{s:>9}" for s in short)
    print(header)
    print("-" * len(header))
    for name in ["ALL"] + TYPES:
        g = groups.get(name, [])
        if not g:
            continue
        line = f"{name:<14}{len(g):>4}"
        for c in cols:
            m = mean([r[c] for r in g])
            line += f"{m:>9.2f}" if m is not None else f"{'-':>9}"
        print(line)

    print("\nHow to read it:")
    print("  Halluc  = share of answers with at least one claim NOT in the chunks (lower is better)")
    print("  Refused = should be HIGH for unanswerable and LOW for answerable")
    print("  Behav   = did it do the right thing for that question type")

    bad = [r for r in rows if r["correctness"] < 1 or not r["behavior_ok"]]
    print(f"\nQuestions to look at by hand ({len(bad)}):")
    for r in bad:
        print(f"  {r['id']} [{r['type']}] correct={r['correctness']} behav={r['behavior_ok']:.0f} "
              f"gold_in_top_k={r['gold_in_top_k']}  -- {r['verdict'].get('reason', '')}")
    print(f"\nFull details: {GEN_FILE} and {JUDGE_FILE}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--report", action="store_true", help="only print the summary")
    p.add_argument("--redo", action="store_true", help="delete old results first")
    args = p.parse_args()

    if args.redo:
        for f in (GEN_FILE, JUDGE_FILE):
            if f.exists():
                f.unlink()
    if not args.report:
        with EVAL_FILE.open(encoding="utf-8") as f:
            questions = [json.loads(line) for line in f if line.strip()]
        stage_generate(questions, args.k)
        stage_judge(questions)
    report()


if __name__ == "__main__":
    main()
