# Retrieval evaluation results

Real embeddings of fictional documents: 42 policies, 40 questions, one small open model. **Not a production benchmark.** The method is in [`EVALUATION.md`](EVALUATION.md), committed before any search was run. Every ranking is in [`evaluation_results.json`](evaluation_results.json).

**In short:** on this dataset, vector search beat hybrid search. Hybrid improved on BM25 every time it changed a result, but it made more vector results worse than better. Metadata filters helped most where the question depended on context, and hid the right answer twice.

## Ranking: 35 questions with an answer

| Method | Hit Rate@1 | Hit Rate@3 | MRR@3 | Recall@3 (5 questions) | Distractor ahead |
| --- | --- | --- | --- | --- | --- |
| Vector | 25/35 (71%) | 32/35 (91%) | 0.800 | 0.50 | 7/27 |
| Vector, filtered | 28/35 (80%) | 31/35 (89%) | 0.829 | 0.70 | 5/27 |
| BM25 | 17/35 (49%) | 24/35 (69%) | 0.581 | 0.37 | 8/27 |
| BM25, filtered | 19/35 (54%) | 23/35 (66%) | 0.595 | 0.47 | 5/27 |
| Hybrid | 22/35 (63%) | 28/35 (80%) | 0.710 | 0.37 | 8/27 |
| Hybrid, filtered | 25/35 (71%) | 28/35 (80%) | 0.757 | 0.63 | 5/27 |

Recall@3 covers only the five questions that need several documents.

### By category

Each cell is **a right document in first place / in the top three**, out of 5 questions.

| Category | Vector | Vector, filtered | BM25 | BM25, filtered | Hybrid | Hybrid, filtered |
| --- | --- | --- | --- | --- | --- | --- |
| paraphrase | 4 / 5 | 4 / 5 | 0 / 0 | 0 / 0 | 1 / 2 | 1 / 2 |
| identifier | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| ambiguous | 3 / 4 | 3 / 4 | 2 / 4 | 2 / 4 | 4 / 4 | 4 / 4 |
| similar_but_wrong | 4 / 5 | 4 / 5 | 3 / 5 | 3 / 5 | 4 / 5 | 4 / 5 |
| outdated | 3 / 5 | 4 / 4 | 2 / 3 | 2 / 2 | 3 / 4 | 3 / 4 |
| metadata | 2 / 4 | 4 / 4 | 2 / 3 | 3 / 3 | 2 / 4 | 4 / 4 |
| regression | 4 / 4 | 4 / 4 | 3 / 4 | 4 / 4 | 3 / 4 | 4 / 4 |

## What changed, question by question

| Change | Better | Worse | Same |
| --- | --- | --- | --- |
| Vector to hybrid | 4: P1, A2, S5, O4 | 9: P2, P3, P5, A1, A4, O1, O5, M3, R3 | 22 |
| Vector to hybrid, both filtered | 3: P1, A2, S5 | 6: P2, P3, P5, A1, A4, O1 | 26 |
| BM25 to hybrid | 7: P1, P4, A1, A2, S3, O2, M3 | 0 | 28 |
| BM25 to hybrid, both filtered | 10: P1, P4, A1, A2, A4, S3, O1, O2, M3, M5 | 0 | 25 |
| Vector to BM25 | 3: A2, S5, O4 | 13: P1, P2, P3, P4, P5, A1, A4, S3, O1, O2, O5, M3, R3 | 19 |
| Vector to BM25, both filtered | 2: A2, S5 | 12: P1, P2, P3, P4, P5, A1, A4, S3, O1, O2, M3, M5 | 21 |
| Adding a filter to vector | 4: O1, M1, M3, M5 | 2: O4, M4 | 29 |
| Adding a filter to BM25 | 4: O5, M1, M5, R3 | 2: O4, M4 | 29 |
| Adding a filter to hybrid | 7: A4, O1, O5, M1, M3, M5, R3 | 2: O4, M4 | 26 |

Moving from vector to hybrid made nine questions worse and four better. With so few questions, a gap that size could be chance.

Positions below are for the first relevant document, without filters.

**Hybrid improved on vector search**

- **P1, S5:** third to second.
- **A2:** third to first, and both required policies were found instead of one.
- **O4:** second to first, but only through an alphabetical tie.

**Hybrid did worse than vector search**

- **P2, P3, P5:** first to 7th, 5th and 29th. These paraphrases share few or no words with their answers.
- **A1, A4:** still first, but other required policies dropped out of the top three.
- **O1:** second to fifth. **M3:** second to third.
- **O5, R3:** first to second, both through alphabetical ties with an archived policy.

## Why hybrid lost here

**RRF rewards appearing in both lists.** A document ranked first in only one list scores 1/61, or 0.0164. A document ranked last of 42 in both lists scores 2/102, or 0.0196. So with this constant and fewer than 62 documents, any document in both lists beats one that is first in only one.

P5 shows it. "Can my ten year old go without a grown-up?" shares no word with the right policy, which vector search ranks first. BM25 matched 28 other policies on words such as "can" and "a", and all 28 moved ahead of it.

**This is partly an effect of the small collection.** Larger systems usually combine only the best results from each list. This experiment doesn't show how hybrid search would do there.

**Ties are settled by name.** RRF gave the right document and an archived one exactly the same score in O4, O5 and R3. Alphabetical order decided all three: one right, two wrong. Had every tie gone hybrid's way, it would have 24 first places, still behind vector search's 25.

## Filters

- **Helped:** O1, M1, M3 and M5 improved for vector search. In M1, M3 and M5 the filter left only two documents, so a top-three result was guaranteed. That shows the value of knowing the context, not better ranking.
- **Hurt:** O4 and M4 lost their only right answer, with every method. These are filter mistakes, not unanswerable questions.
- For vector search, filtering raised first places from 25 to 28 and lowered top-three results from 32 to 31.

## Returning nothing when there is no answer

Without a cut-off, all three methods returned documents for all five unanswerable questions. BM25 can return nothing, but some common word always matched.

With a cut-off chosen on the 10 calibration questions:

| Score used | Applies to | Filter | Calibration | Correctly refused | Wrongly refused |
| --- | --- | --- | --- | --- | --- |
| Best cosine similarity | vector and hybrid | No | 10/10 | 4/5 | 8/35 |
| Best cosine similarity | vector and hybrid | Yes | 10/10 | 4/5 | 8/33 |
| Best BM25 score | BM25 | No | 9/10 | 3/5 | 9/35 |
| Best BM25 score | BM25 | Yes | 9/10 | 3/5 | 11/33 |

**The cosine cut-off got all 10 calibration questions right, then refused 8 good questions.** Vector search had ranked the right policy first for five of them: P2, P4, P5, A3 and S3. It also let through N3, which asks about an error code that doesn't exist. One score isn't enough to decide whether an answer exists, and 10 questions are too few to set it.

When a filter had removed the answer, the cosine and BM25 cut-offs both refused M4 and accepted O4. Those two are counted separately.

## Separate experiment: ignoring common words

Removing 33 common words from what BM25 sees gave mixed results.

| Method | Hit Rate@1 | Hit Rate@3 | MRR@3 | Recall@3 (5 questions) | Distractor ahead |
| --- | --- | --- | --- | --- | --- |
| BM25 without common words | 17/35 (49%) | 23/35 (66%) | 0.571 | 0.17 | 7/27 |
| BM25, filtered, without common words | 19/35 (54%) | 21/35 (60%) | 0.571 | 0.17 | 3/27 |
| Hybrid without common words | 20/35 (57%) | 30/35 (86%) | 0.705 | 0.17 | 8/27 |
| Hybrid, filtered, without common words | 24/35 (69%) | 29/35 (83%) | 0.752 | 0.43 | 5/27 |

It rescued P2, P3 and O1 for hybrid search, and hurt A2, S3 and O2. This doesn't support changing the default.

## Expectations against results

| Expected | Result |
| --- | --- |
| Vector search leads on paraphrases | Yes: 4 first places, against 0 for BM25 and 1 for hybrid |
| BM25 leads on identifiers | **No.** All three methods got all 5 |
| Hybrid is the most even overall | **No.** Its paraphrase results were weak |
| Hybrid loses some paraphrases vector search gets right | Yes: P2, P3 and P5 |
| Filters fix archived and regional cases, and break O4 and M4 | Partly. They broke both, but O1 stayed second for hybrid, and BM25 still ranked O1 and O2 low |
| No method handles unanswerable questions well | Yes |

## Where every method failed

- **A5**, "When do I need to be there?", has almost no meaning to match without knowing what "there" is.
- **R2**, "Who pays for a room if the airline strands me until tomorrow?", ranked no higher than fifth. The website's lab shows a hit for it, using vectors set by hand and five documents.

## Checks on the results

- A separate implementation, sharing no code with this repository, reproduced all 240 rankings and the overall metrics.
- Results were identical across eight Python hash seeds, and with exact float summation in place of the built-in `sum`.
- Generating the embeddings twice on the same machine gave identical files. Another machine may differ slightly, so the saved file is the reference.
- No question, label or setting changed after the first run. While testing that `--check` notices a changed setting, RRF was run once with a constant of 10. Unfiltered hybrid top-three results went from 28 to 29. It was not adopted.

## Limits

See [the protocol](EVALUATION.md#limits). The main ones: 40 written questions, not real traffic; short documents; one embedding model; and a collection small enough to affect how RRF behaves. Differences of one or two questions mean very little.
