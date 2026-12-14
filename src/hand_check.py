"""
Make a checklist to check the LLM judge BY HAND (do not trust a judge blindly).

Reads results/judge_results.jsonl and eval/eval_set.jsonl and writes
notes/hand_check.md with 15 questions: every question the judge marked as a
problem, every partial and conflicting question, then answerable and
unanswerable ones until there are 15.

For each one, read the answer and fill in the two lines. Then count:
  agreement = questions where you agree with the judge / questions checked

Run from the project folder:
  python src\\hand_check.py
"""

import json
from pathlib import Path

JUDGE_FILE = Path("results/judge_results.jsonl")
EVAL_FILE = Path("eval/eval_set.jsonl")
OUT = Path("notes/hand_check.md")
N = 15


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    rows = read_jsonl(JUDGE_FILE)
    refs = {q["id"]: q for q in read_jsonl(EVAL_FILE)}

    picked = [r for r in rows if r["correctness"] < 1 or not r["behavior_ok"]]
    picked += [r for r in rows if r["type"] in ("partial", "conflicting") and r not in picked]
    for t in ("answerable", "unanswerable"):
        for r in rows:
            if len(picked) >= N:
                break
            if r["type"] == t and r not in picked and sum(p["type"] == t for p in picked) < 4:
                picked.append(r)
    picked = sorted(picked[:N], key=lambda r: r["id"])

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        f.write("# Hand check of the LLM judge\n\n")
        f.write("For each question: read the answer, decide yourself, then compare with the judge.\n\n")
        for r in picked:
            q = refs[r["id"]]
            v = r["verdict"]
            f.write(f"## {r['id']} ({r['type']})\n\n")
            f.write(f"**Question:** {r['question']}\n\n")
            f.write(f"**Reference answer:** {q.get('reference_answer', '')}\n\n")
            f.write(f"**System answer:**\n\n> {r['answer'].replace(chr(10), chr(10) + '> ')}\n\n")
            f.write(f"**Judge:** correctness={v.get('correctness')}, behavior_ok={v.get('behavior_ok')}, "
                    f"faithfulness={r['faithfulness']:.2f}. Reason: {v.get('reason', '')}\n\n")
            f.write("- My verdict (correct / partially_correct / incorrect):\n")
            f.write("- I agree with the judge (yes / no), and why:\n\n")
    print(f"Wrote {len(picked)} questions to {OUT}")


if __name__ == "__main__":
    main()
