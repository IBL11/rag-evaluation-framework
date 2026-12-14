"""
Day 4 homework: try 10 questions on the RETRIEVER only and read the results yourself.

It prints the top 5 chunks for each question and writes notes/day4_retrieval_check.md,
a checklist where you write down, for each question, whether the right chunk came back.

Run from the project folder:
  python src\\try_queries.py
"""

from pathlib import Path

from rag import retrieve

# One or two questions of each type we will use in the eval set next week
QUERIES = [
    ("answerable",   "When was Voyager 1 launched?"),
    ("answerable",   "What caused the Space Shuttle Columbia disaster?"),
    ("answerable",   "Which mission brought back samples from the asteroid Bennu?"),  # name not in question
    ("answerable",   "Which rover landed in Gale crater?"),
    ("partial",      "Who commanded Apollo 11 and what did the crew eat for breakfast on launch day?"),
    ("partial",      "How much did Chandrayaan-3 cost and who designed its landing legs?"),
    ("unanswerable", "What is the budget of Sri Lanka's national space programme?"),
    ("conflicting",  "When is the James Webb Space Telescope launched?"),    # 2019 revision vs today
    ("conflicting",  "How many flights has the Ingenuity helicopter made?"), # 2021 revision vs today
    ("conflicting",  "How far is Voyager 1 from Earth?"),                    # 2015 revision vs today
]

K = 5
OUT = Path("notes/day4_retrieval_check.md")


def main():
    lines = ["# Day 4 retrieval check", "",
             "For each question, read the chunks and fill in the two lines under it.", ""]
    for i, (qtype, q) in enumerate(QUERIES, 1):
        chunks = retrieve(q, K)
        print(f"\n[{i}] ({qtype}) {q}")
        lines += [f"## {i}. {q}", f"Type: {qtype}", ""]
        for c in chunks:
            old = " OLD" if c["is_old_revision"] else ""
            preview = c["text"][:110].replace("\n", " ")
            print(f"   {c['rank']}. {c['score']:.3f}{old:4} {c['chunk_id']}")
            print(f"      {preview}...")
            lines.append(f"{c['rank']}. `{c['chunk_id']}` score {c['score']:.3f}{old}")
        lines += ["", "- Right chunk in top 5? (yes / no / not applicable):",
                  "- What I noticed:", ""]

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nChecklist written to {OUT}. Open it in VS Code and fill it in.")


if __name__ == "__main__":
    main()
