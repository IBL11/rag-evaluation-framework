# Evaluating a Small RAG System: Retrieval, Generation, and Failure Attribution

## 1. Summary

I built a retrieval-augmented question answering system over 60 Wikipedia articles about space
missions and evaluated it with 29 hand-labeled questions of four types: answerable, partially
answerable, unanswerable and conflicting. Retrieval is strong: a relevant document was in the top 3
for every question (Hit@3 = 1.00) and MRR is 0.86. Generation is faithful: the LLM judge found no
unsupported claims, and all 6 unanswerable questions were correctly refused. The weak spot is
conflicting information, where the system tends to report only the newest value. An oracle test
shows that no failure came purely from retrieval or purely from generation: in every failed case the
right evidence was retrieved, but it was surrounded by distracting passages. A revised prompt fixed
the partial-answer failure and improved conflict handling in practice, but not on every question.

## 2. System

| Part | Choice | Why |
|---|---|---|
| Documents | 60 Wikipedia articles on space missions (52 current + 8 older revisions), 337,942 words | Public, factual, and older revisions give real conflicting facts |
| Chunking | Split by section, ~250 words, 40 words overlap, "Title > Section:" prefix | Each chunk stays on one topic; the overlap keeps facts at chunk borders whole |
| Embeddings | `BAAI/bge-small-en-v1.5` on CPU (384 dimensions) | Small enough for an 8 GB laptop with no GPU |
| Vector store | ChromaDB, cosine similarity, 2,096 chunks | Simple local store |
| Generator | `openai/gpt-oss-20b` via Groq, temperature 0, K = 5 | Free API; temperature 0 for repeatable results |
| Judge | `openai/gpt-oss-120b` via Groq | Larger model than the generator |

The generator prompt has 6 rules: use only the context, cite every fact as `[chunk_id]`, refuse with
a fixed sentence when the answer is missing, answer the covered part of a partial question,
report both values when sources conflict, and keep answers short. Each passage is shown to the model
with its revision date.

## 3. Evaluation set

29 questions, written and labeled by hand with gold chunk ids:

| Type | n | What a good answer does |
|---|---|---|
| Answerable | 12 | Answers with a citation |
| Partial | 7 | Answers the covered part, says what is missing |
| Unanswerable | 6 | Refuses (includes 2 false-premise questions) |
| Conflicting | 4 | Gives both values with their dates and says the sources disagree |

Conflicting questions use an older and a current revision of the same article:
Voyager 1 distance (130.62 AU in 2014 vs 173 AU in 2026), JWST launch date (planned 30 March 2021
vs launched 25 December 2021), Ingenuity flights (6 in May 2021 vs 72), ISS visitors (15 nations in
2014 vs 26 countries in 2026).

When a fact is the same in the old and the current revision, both chunks are labeled as gold, so
retrieving either one is not counted as a miss.

**Labeling challenges.** Three candidate conflicts were rejected:
- Perseverance launch date: the 2020 revision does not state it, so there is no real conflict.
- Parker Solar Probe closest approach: 6.9 million km from the Sun's *centre* vs 6.16 million km
  from its *surface* look like a conflict but measure different things (a false conflict).
- JWST cost: the old revision gives several historical estimates, so the ground truth is ambiguous.

Good conflicting questions need a fact that is explicitly dated in both revisions and measured the
same way. Two numbers that merely look different are not enough, so every candidate conflict had to
be checked by reading both passages.

## 4. Retrieval results

23 questions with gold chunks (unanswerable questions have none).

| Group | n | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | R@10 | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| All | 23 | 0.74 | 0.48 | 0.32 | 0.48 | 0.90 | 0.96 | 0.98 | 0.96 | 1.00 | 0.86 |
| Answerable | 12 | 0.83 | 0.50 | 0.32 | 0.56 | 0.94 | 0.96 | 0.96 | 0.92 | 1.00 | 0.92 |
| Partial | 7 | 0.57 | 0.38 | 0.26 | 0.43 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.79 |
| Conflicting | 4 | 0.75 | 0.58 | 0.45 | 0.33 | 0.75 | 0.92 | 1.00 | 1.00 | 1.00 | 0.83 |

Hit@K = a gold *document* is in the top K ("relevant document retrieval").

Average similarity of the #1 chunk: answerable 0.800, partial 0.758, conflicting 0.854,
**unanswerable 0.669**.

**Interpretation.**
- Precision falls and recall rises as K grows. This is expected: each question has only 1–3 gold
  chunks, so even a perfect retriever cannot get P@10 much above 0.1–0.3.
- R@1 is low (0.48) because many questions have 2–3 gold chunks (old and new revision) and only one
  can be ranked first.
- The only rank-1 miss was q06 ("Who was the first human to travel into space, and on which
  mission?"). The question does not name the mission, and the embedding matched the words "first
  humans" in the Apollo 8 introduction. The gold Vostok 1 chunk was at rank 2, so with K = 5 the
  generator still received it, and the answer was correct.
- The #1 similarity is clearly lower for unanswerable questions (0.669 vs 0.800), so a similarity
  threshold could flag "no answer". Partial questions (0.758) are close to that range, so a threshold
  alone would not be reliable.

## 5. Generation results

LLM judge, K = 5, all 29 questions, prompt v1. Refusal and citation columns are rule-based (no LLM).

| Group | n | Context relevance | Faithfulness | Hallucination rate | Correctness | Right behaviour | Refused | Citations valid |
|---|---|---|---|---|---|---|---|---|
| All | 29 | 0.55 | 1.00 | 0.00 | 0.93 | 0.90 | 0.24 | 0.94 |
| Answerable | 12 | 0.65 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| Partial | 7 | 0.71 | 1.00 | 0.00 | 0.86 | 0.86 | 0.14 | 0.83 |
| Unanswerable | 6 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | – |
| Conflicting | 4 | 0.80 | 1.00 | 0.00 | 0.75 | 0.50 | 0.00 | 0.92 |

Metric definitions:
- **Context relevance** = relevant retrieved chunks / K (judge decides per chunk)
- **Faithfulness** = answer claims supported by the retrieved chunks / all claims
- **Hallucination rate** = share of answers with at least one unsupported claim
- **Correctness** = 1 correct, 0.5 partially correct, 0 incorrect (judge vs reference answer)
- **Refused** = the whole answer is the refusal sentence
- **Citations valid** = cited ids that were really retrieved / all cited ids

Failed questions: q17 (partial: refused completely, although the Ariane 5 chunk was retrieved),
q26 and q27 (conflicting: gave only the newest value).

**Interpretation.** The system never invented facts: every claim was supported by a retrieved
passage, and all 6 unanswerable questions, including the 2 false-premise ones, were refused instead
of answered. Partial questions were mostly handled well; the one failure (q17) was over-cautious
rather than wrong, refusing the whole question because one part was missing. Conflicting questions
are the weak spot: in 2 of 4 cases the model reported only the newest value, even though the prompt
asked for both. Context relevance is about 0.55 because, with K = 5, most questions have only 1–2
relevant chunks; the other passages are noise, which matters in Section 6.

### 5.1 Checking the judge

15 judge verdicts were checked (all failures, all partial and conflicting questions, and a sample of
the rest). Verdicts were drafted with an LLM assistant and each one was reviewed and confirmed by me.
Agreement with the judge: **15/15**.

The review found two bugs in our own rule-based metrics, which were then fixed (the table above uses
the fixed rules):
- **Refusal detection false positive (q15):** a correct partial answer containing "I don't know
  based on the provided documents who painted the rover's wheels" was counted as a refusal. The rule
  now counts only answers that are entirely the refusal sentence (partial Refused: 0.29 → 0.14).
- **Malformed citation not detected (q14):** the answer cited `[c022]` without the document name.
  The citation check now catches this and counts it as invalid.

The judge itself has limits. It is from the same model family as the generator, so it may favour
its style of answer. The 15 checked cases were mostly easy, so 100% agreement does not prove it is
reliable on hard cases. In fact, the prompt-fix run (Section 7) showed the judge being strict on
exact wording in borderline cases.

## 6. Failure attribution: retrieval or generation?

**Method (oracle test).** Each question with gold chunks was answered again with *only* the gold
chunks as context, then judged the same way. Every question was labeled:

| Label | Meaning |
|---|---|
| ok | Correct answer with the right behaviour |
| retrieval_failure | Gold not in the top K, and the gold-only context fixes it |
| retrieval_noise | Gold was in the top K, but extra chunks confused the model; gold-only context fixes it |
| generation_failure | The model fails even with only the gold chunks |
| hallucination | An unanswerable question was answered instead of refused |

**Results.**

| Type | n | RAG ok | Oracle ok |
|---|---|---|---|
| All (with gold) | 23 | 0.87 | 0.96 |
| Answerable | 12 | 1.00 | 1.00 |
| Partial | 7 | 0.86 | 1.00 |
| Conflicting | 4 | 0.50 | 0.75 |

| Label | Count |
|---|---|
| ok | 26 |
| retrieval_noise | 3 (q17, q26, q27) |
| retrieval_failure | 0 |
| generation_failure | 0 |
| hallucination | 0 |

**Conclusion.** No failure came purely from retrieval: the right evidence was always retrieved.
No failure came purely from generation either: with clean context the model answered all three
failed questions correctly. All three failures came from the interaction of the two stages. Low
precision (P@5 = 0.32) surrounded the right evidence with distracting passages, and the generator was
not robust to that noise. So fixes can target either stage: fewer or reranked chunks on the retrieval
side, or a more robust prompt on the generation side.

**An honest anomaly.** In the oracle run, q29 (ISS visitors) gave only the 2026 value (26
countries) and ignored the 2014 passage, the same error as q26 and q27 in the RAG run, although q29
was correct in the full RAG run. So conflict handling is not only a noise problem: the generator
tends to drop the older value, and which question fails changes between runs. The oracle is
therefore not a perfect upper bound, especially with only 4 conflicting questions. This points to a
generation-side fix (Section 7).

## 7. Improvement: conflict-aware prompt

**Change:** prompt v2 adds an explicit conflict check with a fixed answer pattern
("According to the <date> revision… The sources conflict…") and asks the model to answer each part
of a multi-part question separately. Same K, model and judge. All 29 questions were re-run to check
for regressions.

| Type | Correct v1 | Correct v2 | Behaviour v1 | Behaviour v2 |
|---|---|---|---|---|
| All | 0.93 | 0.95 | 0.90 | 0.93 |
| Answerable | 1.00 | 1.00 | 1.00 | 1.00 |
| Partial | 0.86 | 1.00 | 0.86 | 1.00 |
| Unanswerable | 1.00 | 1.00 | 1.00 | 1.00 |
| Conflicting | 0.75 | 0.62 | 0.50 | 0.50 |

Faithfulness stayed 1.00 and the hallucination rate 0.00 in both versions.

The per-part rule fixed the partial question q17 ("Ariane 5" + "the documents do not say how many
people…"), with no regressions on answerable or unanswerable questions. For conflicting questions
the judge scores did not improve, but reading the answers shows more progress than the numbers:
- **q27** now gives both dates with their revision dates and says the sources conflict. The judge
  gave 0.5 only because it said "March 2021" instead of "30 March 2021".
- **q28** gives both counts with their dates but does not use the word "conflict", which the judge
  counted as a regression.
- **q26** (Voyager distance) still reports only the 2026 value. A likely cause is the data-quality
  issue in Section 8: the 2014 passage contains a rendered "as of December 1, 2026" date, so it looks
  current to the model.

These borderline cases also show that the judge is strict on exact wording, which the 15-case hand
check did not reveal. Overall, v2 is the better prompt: it fixed one real failure, partly fixed
another, and introduced no real regressions, but conflict handling is still not reliable.

## 8. Limitations

- **Small evaluation set:** 29 questions (23 with gold). One question changes a metric by about
  0.04; only 4 conflicting questions.
- **Question bias:** most questions name the mission directly, which makes retrieval easier than
  real user questions (see q06).
- **Gold labels found by keyword search:** relevant chunks without the keyword may be missing,
  which would understate precision and recall.
- **Data quality:** old revisions were rendered with today's templates, so some "as of" dates show
  2026 inside 2014 text; superscripts were lost (10^10 became "10 10").
- **LLM judge:** same model family as the generator; checked on 15 cases only; strict on exact
  wording in borderline cases.
- **Single run:** results were not repeated, so run-to-run variation is not measured (the q29
  anomaly suggests it matters).

## 9. Future work

- **Hybrid search (BM25 + embeddings) or a reranker**, for descriptive questions that do not name
  the mission, like q06.
- **Less noise in the context:** a smaller K, or a similarity threshold, since all failures were
  caused by distracting passages.
- **Better conflict handling:** group passages by article and revision date before generation, and
  fix the rendered dates in old revisions.
- **A stronger evaluation:** a judge from a different model family, a larger evaluation set with
  more descriptive and conflicting questions, and repeated runs to measure variation.

## Appendix: how to reproduce

```
python src\download_docs.py
python src\chunk_docs.py
python src\build_index.py
python src\eval_retrieval.py
python src\eval_generation.py
python src\oracle_test.py
python src\prompt_fix.py
```
