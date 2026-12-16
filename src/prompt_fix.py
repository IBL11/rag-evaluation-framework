"""
Dec 17: fix the weakest spot we found and measure BEFORE vs AFTER.

Baseline finding: for conflicting questions the model gave only the newest value
(Behav 0.50), even though the chunks with both values were retrieved and the
oracle test showed this is a GENERATION problem. So we change the PROMPT, not
the retriever.

What changes (prompt v2), everything else stays the same (same K, same model, same judge):
  - rule 4 (partial): answer each part of the question separately
  - rule 5 (conflict): an explicit check step, and a fixed sentence pattern with both
    values and their revision dates

It runs ALL 29 questions again with prompt v2, so we can also see if the fix
broke anything else (a "regression"). Results go to results/v2/ and the
baseline files in results/ are not touched.

Run from the project folder:
  python src\\prompt_fix.py             (run v2 + before/after table)
  python src\\prompt_fix.py --report    (only the table)
"""

import argparse
import json
from pathlib import Path

import eval_generation as ev
import rag

SYSTEM_PROMPT_V2 = """You answer questions about space missions using ONLY the context passages provided.

Rules:
1. Use only facts from the context. Do not use your own knowledge.
2. After every fact, cite the passage it came from in square brackets, like [voyager_1_c003].
3. If the context does not contain the answer, reply exactly: "I don't know based on the provided documents."
4. If the question has more than one part, answer each part separately. For a part the context
   does not cover, say "The documents do not say <that part>." Never skip a part that IS covered.
5. Conflict check (do this before you answer): look at the revision date of each passage. If passages
   with different revision dates give different values for what is asked, you MUST give every value
   with its date, in this pattern:
   "According to the <date> revision, <value> [id]. According to the <date> revision, <value> [id].
   The sources conflict; the newer revision is probably more up to date."
   Never report only one of the values.
6. Keep the answer short: at most 5 sentences."""

V2_DIR = Path("results/v2")
BASE_JUDGE = Path("results/judge_results.jsonl")
TYPES = ["answerable", "partial", "unanswerable", "conflicting"]
COLS = [("correctness", "Correct"), ("behavior_ok", "Behav"),
        ("faithfulness", "Faith"), ("hallucination", "Halluc")]


def run_v2(k):
    rag.SYSTEM_PROMPT = SYSTEM_PROMPT_V2            # build_messages() reads this
    ev.GEN_FILE = V2_DIR / "generation_results.jsonl"
    ev.JUDGE_FILE = V2_DIR / "judge_results.jsonl"
    V2_DIR.mkdir(parents=True, exist_ok=True)
    with open("eval/eval_set.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    ev.stage_generate(questions, k)
    ev.stage_judge(questions)


def mean(rows, col):
    return sum(r[col] for r in rows) / len(rows) if rows else float("nan")


def report():
    before = {r["id"]: r for r in ev.read_jsonl(BASE_JUDGE)}
    after = {r["id"]: r for r in ev.read_jsonl(V2_DIR / "judge_results.jsonl")}
    ids = sorted(set(before) & set(after))
    if not ids:
        print("No v2 results yet.")
        return

    print(f"\nBEFORE (prompt v1) vs AFTER (prompt v2), {len(ids)} questions\n")
    header = f"{'group':<14}{'n':>4}" + "".join(f"{s + ' v1':>12}{s + ' v2':>12}" for _, s in COLS)
    print(header)
    print("-" * len(header))
    for t in ["ALL"] + TYPES:
        g = [i for i in ids if t == "ALL" or before[i]["type"] == t]
        if not g:
            continue
        line = f"{t:<14}{len(g):>4}"
        for col, _ in COLS:
            line += f"{mean([before[i] for i in g], col):>12.2f}{mean([after[i] for i in g], col):>12.2f}"
        print(line)

    def ok(r):
        return r["correctness"] == 1.0 and r["behavior_ok"] == 1.0

    fixed = [i for i in ids if not ok(before[i]) and ok(after[i])]
    broke = [i for i in ids if ok(before[i]) and not ok(after[i])]
    print(f"\nFixed by v2 ({len(fixed)}): {', '.join(fixed) or 'none'}")
    print(f"Broken by v2, regressions ({len(broke)}): {', '.join(broke) or 'none'}")
    for i in fixed + broke:
        print(f"\n--- {i} [{before[i]['type']}] {before[i]['question']}")
        print(f"  v1: {before[i]['answer'][:300]}")
        print(f"  v2: {after[i]['answer'][:300]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.report:
        run_v2(args.k)
    report()


if __name__ == "__main__":
    main()
