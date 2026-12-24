# Retrieval evaluation protocol

An illustrative experiment: real embeddings of fictional documents. It compares vector search, BM25 and hybrid search, with and without metadata filters. It is **not a production benchmark**.

This protocol, the dataset and the evaluation code were committed before any embeddings existed and before any search was run on the dataset.

## Dataset

[`evaluation_dataset.json`](evaluation_dataset.json) holds 42 fictional airline policies, 40 evaluation questions and 10 separate calibration questions. Only a policy's text is searched, never its ID or metadata.

There are five questions in each category:

| Category | What it tests |
| --- | --- |
| `paraphrase` | The question and the answer use different words |
| `identifier` | Codes and abbreviations, including near-identical ones |
| `ambiguous` | More than one policy is relevant |
| `similar_but_wrong` | A policy close in meaning doesn't answer the question |
| `outdated` | An archived policy competes with its replacement |
| `metadata` | The question depends on context outside its text |
| `no_answer` | Nothing in the collection answers the question |
| `regression` | Cases that should keep working |

### How a question is labelled

| Field | Meaning |
| --- | --- |
| `answer_rule: any` | 30 questions. Any one of the listed documents answers it |
| `answer_rule: all` | 5 questions. A complete answer needs every listed document |
| `answer_rule: none` | 5 questions. No document answers it |
| `distractor_document_ids` | Documents likely to compete that don't answer the question, or answer it wrongly |
| `metadata_filter`, `filter_source` | The filter, and where a real application would get each value |
| `filter_effect` | Whether the filter keeps the right answer or removes it |

### Filters

Filters use only what an application could know before searching: a default of current policies only, the booking's departure airport or country, or the help page the traveler asked from.

Two filters remove the right answer on purpose. These questions **have** an answer, so they are never counted as unanswerable:

- **O4** asks what an old rule used to say, and the default hides archived policies.
- **M4** needs a policy marked for all regions, and the existing filter matches one exact value.

The exact-match filters for region and topic leave only two documents to search in M1, M2, M3, M4 and M5. When the answer is one of them, a top-three hit is guaranteed and says nothing about ranking. Results flag these cases.

### Changes from the label review, made before any search

- **O3** was reworded to ask about a refundable ticket. The SAVER rule also pays a credit, so the first wording had two defensible answers.
- **A5** no longer accepts online check-in as an answer to "When do I need to be there?", because it isn't a place.
- **A1, A2, A4, A5 and M5** now require every listed document. Each one alone is incomplete, or wrong for some travelers.
- "Misleading" documents were renamed "distractors", because some are only off-topic, not wrong.

## Methods

Six configurations: vector, BM25 and hybrid, each with and without the filter. All use the existing indexes in this directory with their existing defaults: BM25 `k1=1.2` and `b=0.75`, RRF `k=60`. Nothing is tuned. K is 3.

Embeddings come from `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision. `evaluation_vectors.json` records the revision, weights hash, dimensions, normalization and package versions.

## Ranking metrics

These use only the 35 questions with an answer.

| Metric | Used for |
| --- | --- |
| Hit Rate@1 and @3 | Is a relevant document first, or in the first three? |
| MRR@3 | How high is the first relevant document? Zero below third place |
| Recall@3 | The five `all` questions only: what share of the required documents was found? |
| Distractor ahead | Does a distractor rank above every relevant document? |

- Results are reported overall and by category, with counts.
- The two questions whose filter removes the answer stay in the overall figures, because leaving them out would flatter filtering. They are also reported on their own.
- Methods are compared question by question. A change is listed when the first relevant document moves within, into or out of the top three, or when Recall@3 changes. Improvements and regressions are both listed.
- With 35 questions, one question moves Hit Rate by about 3 points. No statistical significance is claimed.

**Ties** are broken alphabetically by document ID, as in the existing code. RRF produces exact ties easily, so results flag every case where the first relevant document is tied with another.

## When there is no answer

Vector search returns the nearest documents however far away they are, and hybrid search ranks every candidate. Neither knows when to return nothing. BM25 returns nothing only when no word matches.

This is evaluated separately from ranking:

1. A cut-off is chosen on the 10 calibration questions, five with an answer and five without. It is the one that gets the most of them right, and the lowest if several tie.
2. It is then applied unchanged to the evaluation questions.
3. Two counts are reported together: unanswerable questions refused, and answerable questions wrongly refused.

Cosine and BM25 scores each get their own cut-off, because they aren't on the same scale and are never compared. Hybrid search uses the cosine cut-off: an RRF score reflects rank positions, not how well a document matches.

Ten calibration questions give only a rough cut-off. They are separate questions, but they search the same documents.

## What went wrong, by name

| Outcome | Meaning |
| --- | --- |
| `no_candidates` | The filter matched no documents at all |
| `answer_removed_by_filter` | The answer exists, but the filter excluded it |
| `answer_not_matched` | The answer was searchable, but BM25 found no shared word |
| `answer_below_top_k` | The answer was ranked, but below third place |
| `unanswerable_returned_results` | Nothing answers the question, and search returned documents anyway |
| `unanswerable_returned_nothing` | Nothing answers the question, and search returned nothing |

No dataset question produces `no_candidates`. It is covered by a unit test.

## Separate experiment: common words

The BM25 code counts words such as "the" as evidence. A separate run removes Lucene's 33 default English stop words from the text BM25 sees. It isn't part of the main comparison.

## Expectations, written before the run

- Vector search leads on paraphrases. BM25 leads on identifiers.
- Hybrid search is the most even overall, but loses some paraphrases that vector search gets right.
- Filters fix the archived and regional cases, and break O4 and M4.
- No method handles unanswerable questions well.

## Rules after the run

- Questions, labels and settings don't change to improve a result. A real labelling mistake is fixed in its own commit, with both results reported.
- No check requires one method to beat another.

## Limits

- Forty questions, written alongside the policies by the same process. They aren't real traffic.
- Policies are one to three sentences. Real documents are longer and need splitting.
- One small English embedding model. Results don't transfer to others.
- Filters are supplied. Working out the right filter is a separate problem.
- It measures whether the right document was found, not whether a model would answer well with it.
- Search is exact and in memory, so nothing here describes speed or scale.
