# Retrieval evaluation results

Real embeddings of fictional documents: 42 policies, 40 questions, one small open model. **Not a production benchmark.** The method is in [`EVALUATION.md`](EVALUATION.md), committed before any search was run. [`evaluation_results.json`](evaluation_results.json) records, for each question and method, the top three results, the position of the first right document, and diagnostics. It doesn't list the full ranking of all 42 documents.

**In short:** on these questions, vector search placed a right document first more often than hybrid search did. Hybrid did better than BM25. Most of the gain from filters came from cases where the filter left only two documents to choose from, and filters hid the right answer twice.

These counts describe 40 curated, synthetic questions. They aren't a random sample of real queries, so they don't estimate how often one method would beat another anywhere else.

## Ranking: 35 questions with an answer

| Method | Hit Rate@1 | Hit Rate@3 | MRR@3 | Distractor ahead |
| --- | --- | --- | --- | --- |
| Vector | 25/35 | 32/35 | 0.800 | 7/27 |
| Vector, filtered | 28/35 | 31/35 | 0.829 | 5/27 |
| BM25 | 17/35 | 24/35 | 0.581 | 8/27 |
| BM25, filtered | 19/35 | 23/35 | 0.595 | 5/27 |
| Hybrid | 22/35 | 28/35 | 0.710 | 8/27 |
| Hybrid, filtered | 25/35 | 28/35 | 0.757 | 5/27 |

Hit Rate and MRR count only the first right document. They say nothing about whether a question that needs several documents got all of them.

## Evidence coverage: 5 questions that need several documents

**Recall@3** is the average share of the required documents found in the top three. **Complete** counts questions where every required document was there.

| Method | Recall@3 | Complete |
| --- | --- | --- |
| Vector | 0.50 | 2/5 |
| Vector, filtered | 0.70 | 3/5 |
| BM25 | 0.37 | 1/5 |
| BM25, filtered | 0.47 | 1/5 |
| Hybrid | 0.37 | 1/5 |
| Hybrid, filtered | 0.63 | 2/5 |

- **A5** found nothing with any method. **M5** was complete only when its filter left exactly the two required documents.
- **A1 and A4** are where Hit Rate misleads. Hybrid search put a right document first for both, but found only half of what A1 needed, and a third of what A4 needed without a filter. Vector search found everything for both.
- **A2** went the other way: hybrid and BM25 found both documents, and vector search found one.

## By category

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

`hybrid.py` gives each document this score, where a missing BM25 match adds nothing:

```text
score = 1 / (60 + vector rank) + 1 / (60 + BM25 rank)
```

Take P5, "Can my ten year old go without a grown-up?" The right policy, KID-1, shares no word with it. BM25 matched 28 other policies on words such as "can" and "a".

| Document | Vector rank | BM25 rank | Score | Final place |
| --- | --- | --- | --- | --- |
| KID-3 (babies) | 2 | 3 | 1/62 + 1/63 = 0.0320 | 1 |
| BAG-16 (bag fees) | 36 | 27 | 1/96 + 1/87 = 0.0219 | 28 |
| **KID-1 (the answer)** | **1** | none | 1/61 = 0.0164 | **29** |

The bag-fee policy was 36th and 27th, and still beat the document vector search ranked first.

This isn't special to P5. A document that is first in only one list scores 1/61. A document that is last in both lists of N documents scores 2/(60 + N), which is higher whenever N is below 62. **This collection has 42 documents, so any document in both lists always beats one found in only one.**

That makes the result partly an effect of the collection's size. Systems with larger collections often combine only the top results of each list. This experiment doesn't show how hybrid search would do there.

**Ties are settled by name.** RRF gave the right document and an archived one exactly the same score in O4, O5 and R3. Alphabetical order decided all three: one right, two wrong. Had every tie gone hybrid's way, it would have 24 first places, still behind vector search's 25.

## Filters

The filters leave either 38 documents or only 2. With three or fewer, there is little left to rank, so the two groups are reported apart. Rows without a filter use the same questions, but search all 42 documents.

| Method | 30 questions, 38 documents left: first / top three | 5 questions, 2 documents left: first / top three |
| --- | --- | --- |
| Vector | 23 / 28 | 2 / 4 |
| Vector, filtered | 24 / 27 | 4 / 4 |
| BM25 | 15 / 21 | 2 / 3 |
| BM25, filtered | 16 / 20 | 3 / 3 |
| Hybrid | 20 / 24 | 2 / 4 |
| Hybrid, filtered | 21 / 24 | 4 / 4 |

**Small pools: M1, M2, M3, M4 and M5.** Every one has two documents left.

- In M1, M2, M3 and M5 the answer is one of the two. Vector and hybrid search rank every document left, so a top-three result was guaranteed. First place wasn't, except in M5, where both documents are right. All three gains for vector search here (M1, M3 and M5) come from narrowing the choice, not from better ranking.
- In M4 the filter removed the only right answer.
- **BM25 has no such guarantee.** It returns only documents that share a word with the question. In M3 the right policy was one of two left, and BM25 returned nothing. The results file records the two facts separately, as `answer_in_small_pool` and `top_k_guaranteed`.

**Larger pools: the other 30 questions.** Here the only filter is "current policies only", which removes four archived documents.

- **Vector search gained one question: O1.** The archived rule that had been first was gone.
- **BM25 gained O5 and R3. Hybrid gained A4, O1, O5 and R3.** Each time, removing archived documents let the right ones move up.
- **O4 was lost by every method,** because its right answer is an archived policy.

O4 and M4 are filter mistakes, not unanswerable questions, and are never counted as such.

## Returning nothing when there is no answer

Without a cut-off, all three methods returned documents for all five unanswerable questions. BM25 can return nothing, but some common word always matched.

The calibration questions and the rule for choosing a cut-off were committed in `c7759a2`, before any embeddings existed. The cut-off values were then calculated in the same run as the first results, from the calibration questions alone. Running that frozen code with no evaluation questions loaded gives the same values.

| Score used | Applies to | Filter | Cut-off | Calibration | Correct abstentions | False abstentions |
| --- | --- | --- | --- | --- | --- | --- |
| Best cosine similarity | vector and hybrid | No | 0.419 | 10/10 | 4/5 | 8/35 |
| Best cosine similarity | vector and hybrid | Yes | 0.419 | 10/10 | 4/5 | 8/33 |
| Best BM25 score | BM25 | No | 4.239 | 9/10 | 3/5 | 9/35 |
| Best BM25 score | BM25 | Yes | 4.026 | 9/10 | 3/5 | 11/33 |

- **Correct abstention:** an unanswerable question was refused. **False abstention:** a question whose answer was searchable was refused.
- Rows with a filter leave out O4 and M4, because the filter had removed their answers. Both cut-offs refused M4 and accepted O4.

Without a filter, using cosine similarity:

| | Questions |
| --- | --- |
| Correct abstentions, 4 of 5 | N1, N2, N4, N5 |
| Missed abstention, 1 of 5 | N3, an error code that doesn't exist |
| False abstentions, 8 of 35 | P1, P2, P4, P5, A3, A5, S3, M5 |

**The cut-off got all 10 calibration questions right, and that didn't carry over.** Vector search had ranked a right policy first for five of the eight it wrongly refused: P2, P4, P5, A3 and S3. N3 scored higher than all eight, so no single cosine cut-off could refuse N3 and keep any of them.

## Separate experiment, planned in advance: ignoring common words

This was part of the committed protocol, but it isn't part of the main comparison. Removing 33 common words from what BM25 sees gave mixed results.

| Method | Hit Rate@1 | Hit Rate@3 | MRR@3 | Distractor ahead |
| --- | --- | --- | --- | --- |
| BM25, without common words | 17/35 | 23/35 | 0.571 | 7/27 |
| BM25, filtered, without common words | 19/35 | 21/35 | 0.571 | 3/27 |
| Hybrid, without common words | 20/35 | 30/35 | 0.705 | 8/27 |
| Hybrid, filtered, without common words | 24/35 | 29/35 | 0.752 | 5/27 |

| Method | Recall@3 | Complete |
| --- | --- | --- |
| BM25, without common words | 0.17 | 0/5 |
| BM25, filtered, without common words | 0.17 | 0/5 |
| Hybrid, without common words | 0.17 | 0/5 |
| Hybrid, filtered, without common words | 0.43 | 1/5 |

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

- A separate implementation, sharing no code with this repository, reproduced all 240 recorded results (the top three and the position of the first right document) and the overall metrics.
- Rankings were the same across Python hash seeds, which change the order BM25 adds up its terms.
- CI recalculates everything on Python 3.12 and requires the saved file to be byte-identical. An early version would have failed that: Python 3.12 adds decimals differently, which changed the last digits of some averages, but no ranking or count.
- Generating the embeddings twice on the same machine gave identical files. Another machine may differ slightly, so the saved file is the reference.
- No question, label, setting or ranking changed after the first run.

## Erratum and labelling judgments

The dataset is frozen, so these are recorded here instead of being edited in place. No question, label or result is affected.

- **Erratum, P1.** Its `failure_mode` says "No shared words. Keyword search has nothing to match." That's wrong. The question and BAG-20 share "the" and "up", and BM25 ranks BAG-20 eighth. They share no words that carry the meaning.
- **R2 is a judgment.** "Who pays for a room if the airline strands me until tomorrow?" is labelled IRR-2, which assumes the airline caused an overnight cancellation. If weather caused it, IRR-3 would apply and the answer would be the opposite.
- **A5 is a judgment.** "When do I need to be there?" is labelled with the two bag-drop deadlines, which assumes "there" is the airport and the traveler is checking a bag. Someone with only a cabin bag might reasonably expect a different answer.

Other readings of R2 and A5 are reasonable. The labels say what this experiment counted, not the only right interpretation.

## Added after the results were seen

Nothing here is part of the frozen experiment, and none of it changed a ranking or a headline figure.

- **Exploratory: RRF constant of 10.** While testing that `--check` notices a changed setting, hybrid search was run once with 10 instead of 60. Unfiltered top-three results went from 28 to 29. The setting was not adopted, and the run isn't in the results file. Choosing a constant this way would mean tuning on the evaluation questions. It would need new ones.
- **Reporting: small filter pools.** The protocol said these cases would be flagged. Reporting them as a separate group was added during review, using the same rankings. A later review found that one flag, `guaranteed_by_filter`, was wrong for BM25. It was replaced by the two fields described under Filters.

## Limits

- The questions are synthetic, and written to test specific failures. They aren't a sample of production queries, and no result here should be read as a rate that applies elsewhere.
- Documents are short, there is one small embedding model, and the collection is small enough to affect how RRF behaves.
- The rest are in [the protocol](EVALUATION.md#limits).
