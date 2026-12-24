"""Compare vector, BM25 and hybrid retrieval on the labelled evaluation dataset.

    python semantic_search/strategy_evaluation.py           print a summary
    python semantic_search/strategy_evaluation.py --write   save the results file
    python semantic_search/strategy_evaluation.py --check   fail if results changed

Uses saved embeddings, so it needs no model, key or network. EVALUATION.md
explains the protocol. No check here requires one method to beat another.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from hybrid import HybridSearchIndex
from retrieval import InMemoryVectorIndex


HERE = Path(__file__).parent
DATASET_PATH = HERE / "evaluation_dataset.json"
VECTORS_PATH = HERE / "evaluation_vectors.json"
RESULTS_PATH = HERE / "evaluation_results.json"

METHODS = ("vector", "bm25", "hybrid")
# Lucene's default English stop words, used only in the separate experiment.
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split()
)
SCORE_TOLERANCE = 1e-9

Ranking = list[tuple[str, float]]


# --- Metrics for one question ---


def first_relevant_rank(ranked_ids: Sequence[str], relevant: set[str]) -> int | None:
    return next(
        (rank for rank, item in enumerate(ranked_ids, start=1) if item in relevant),
        None,
    )


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined without a relevant document")
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def answer_is_tied(ranking: Ranking, relevant: set[str]) -> bool:
    """True when the first right answer shares its score with a wrong document."""
    rank = first_relevant_rank([item for item, _ in ranking], relevant)
    if rank is None:
        return False
    score = ranking[rank - 1][1]
    return any(
        item not in relevant and isclose(other, score, rel_tol=0, abs_tol=SCORE_TOLERANCE)
        for item, other in ranking
    )


def diagnose(
    relevant: set[str], candidate_ids: set[str], rank: int | None, returned: int, k: int
) -> str:
    """Name what happened, so different failures are never counted as one."""
    if not relevant:
        return "unanswerable_returned_results" if returned else "unanswerable_returned_nothing"
    if not candidate_ids:
        return "no_candidates"
    if not relevant & candidate_ids:
        return "answer_removed_by_filter"
    if rank is None:
        return "answer_not_matched"
    if rank > k:
        return "answer_below_top_k"
    return "answer_first" if rank == 1 else "answer_in_top_k"


# --- Running the searches ---


def without_stop_words(text: str) -> str:
    kept = re.sub(
        r"[A-Za-z0-9]+",
        lambda match: "" if match.group().lower() in STOP_WORDS else match.group(),
        text,
    )
    return kept if kept.strip() else "-"


class Corpus:
    """The existing indexes, loaded with the same documents."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        vectors: dict[str, list[float]],
        prepare_text: Callable[[str], str] = lambda text: text,
    ) -> None:
        self.documents = documents
        self.prepare_text = prepare_text
        self.vector_index = InMemoryVectorIndex()
        self.hybrid_index = HybridSearchIndex()
        for document in documents:
            item = document["document_id"]
            self.vector_index.add(
                item, document["text"], vectors[item], metadata=document["metadata"]
            )
            self.hybrid_index.add(
                item,
                prepare_text(document["text"]),
                vectors[item],
                metadata=document["metadata"],
            )

    def candidate_ids(self, filters: dict[str, Any]) -> set[str]:
        return {
            document["document_id"]
            for document in self.documents
            if all(document["metadata"].get(key) == value for key, value in filters.items())
        }

    def rank(
        self, method: str, text: str, vector: list[float], filters: dict[str, Any]
    ) -> Ranking:
        """Return the complete ranking, so a miss shows how far down the answer was."""
        options = {"k": len(self.documents), "metadata_filter": filters}
        if method == "vector":
            results = self.vector_index.search(vector, **options)
        elif method == "bm25":
            results = self.hybrid_index.search_lexical(self.prepare_text(text), **options)
        elif method == "hybrid":
            results = self.hybrid_index.search(self.prepare_text(text), vector, **options)
        else:
            raise ValueError(f"unknown method: {method}")
        return [(result.document_id, result.score) for result in results]


def evaluate_case(
    corpus: Corpus, case: dict[str, Any], vector: list[float], method: str, filtered: bool, k: int
) -> dict[str, Any]:
    filters = case["metadata_filter"] if filtered else {}
    relevant = set(case["relevant_document_ids"])
    candidates = corpus.candidate_ids(filters)
    ranking = corpus.rank(method, case["query_text"], vector, filters)
    ranked_ids = [item for item, _ in ranking]
    rank = first_relevant_rank(ranked_ids, relevant)
    # Two different facts. The filter can leave K documents or fewer, one of them
    # right. Only vector and hybrid search must then return it, because they rank
    # every candidate. BM25 returns nothing for a document that shares no word.
    answer_in_small_pool = len(candidates) <= k and bool(relevant & candidates)
    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "outcome": diagnose(relevant, candidates, rank, len(ranking), k),
        "candidates": len(candidates),
        "top": [
            {"document_id": item, "score": round(score, 6)} for item, score in ranking[:k]
        ],
    }
    if relevant:
        distractor_rank = first_relevant_rank(ranked_ids, set(case["distractor_document_ids"]))
        result.update(
            first_relevant_rank=rank,
            recall_at_k=(
                recall_at_k(ranked_ids, relevant, k) if case["answer_rule"] == "all" else None
            ),
            distractor_ahead=distractor_rank is not None
            and (rank is None or distractor_rank < rank),
            answer_tied=answer_is_tied(ranking, relevant),
            answer_in_small_pool=answer_in_small_pool,
            top_k_guaranteed=answer_in_small_pool and method != "bm25",
        )
    return result


# --- Summaries ---


def summarize(
    cases: list[dict[str, Any]], results: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    """Average the ranking metrics. Unanswerable questions are rejected."""
    if any(case["answer_rule"] == "none" for case in cases):
        raise ValueError("unanswerable questions have no ranking metrics")
    ranks = [result["first_relevant_rank"] for result in results]
    recalls = [r["recall_at_k"] for r in results if r["recall_at_k"] is not None]
    with_distractors = [
        result
        for case, result in zip(cases, results, strict=True)
        if case["distractor_document_ids"]
    ]
    total = len(cases)
    # fsum gives the same digits on every Python version. sum() changed in 3.12.
    return {
        "cases": total,
        "hits_at_1": sum(rank == 1 for rank in ranks),
        "hits_at_k": sum(rank is not None and rank <= k for rank in ranks),
        "hit_rate_at_1": sum(rank == 1 for rank in ranks) / total,
        "hit_rate_at_k": sum(rank is not None and rank <= k for rank in ranks) / total,
        "mrr_at_k": fsum(1 / rank for rank in ranks if rank is not None and rank <= k) / total,
        "multi_document_cases": len(recalls),
        "recall_at_k": fsum(recalls) / len(recalls) if recalls else None,
        "complete_answers_at_k": sum(recall == 1 for recall in recalls),
        "distractor_cases": len(with_distractors),
        "distractor_ahead": sum(result["distractor_ahead"] for result in with_distractors),
        "answer_tied": sum(result["answer_tied"] for result in results),
        "answer_in_small_pool": sum(result["answer_in_small_pool"] for result in results),
        "top_k_guaranteed": sum(result["top_k_guaranteed"] for result in results),
    }


def compare(
    before: list[dict[str, Any]], after: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    """List every question whose top-K answer got better or worse."""

    def value(result: dict[str, Any]) -> tuple[float, float]:
        rank = result["first_relevant_rank"]
        return (1 / rank if rank is not None and rank <= k else 0.0, result["recall_at_k"] or 0.0)

    changes: dict[str, Any] = {"improved": [], "regressed": [], "mixed": [], "unchanged": 0}
    for old, new in zip(before, after, strict=True):
        if "first_relevant_rank" not in old:
            continue
        differences = [b - a for a, b in zip(value(old), value(new))]
        better, worse = any(d > 0 for d in differences), any(d < 0 for d in differences)
        if not better and not worse:
            changes["unchanged"] += 1
            continue
        kind = "mixed" if better and worse else "improved" if better else "regressed"
        changes[kind].append(
            {
                "case_id": old["case_id"],
                "rank_before": old["first_relevant_rank"],
                "rank_after": new["first_relevant_rank"],
                "recall_before": old["recall_at_k"],
                "recall_after": new["recall_at_k"],
            }
        )
    return changes


# --- Deciding when to return nothing ---


def choose_cutoff(scores: list[float], answerable: list[bool]) -> tuple[float, int]:
    """Return the lowest cut-off that gets the most calibration questions right.

    A question is refused when its best score is below the cut-off.
    """
    ordered = sorted(set(scores))
    options = [ordered[0], *((a + b) / 2 for a, b in zip(ordered, ordered[1:]))]
    options.append(ordered[-1] + 1.0)

    def correct(cutoff: float) -> int:
        return sum((score >= cutoff) == can for score, can in zip(scores, answerable, strict=True))

    best = max(correct(option) for option in options)
    return next(option for option in options if correct(option) == best), best


def evaluate_abstention(
    corpus: Corpus,
    dataset: dict[str, Any],
    query_vectors: dict[str, list[float]],
    signal: str,
    filtered: bool,
) -> dict[str, Any]:
    def best_score(case: dict[str, Any]) -> float:
        filters = case["metadata_filter"] if filtered else {}
        vector = query_vectors[case["case_id"]]
        ranking = corpus.rank(signal, case["query_text"], vector, filters)
        return ranking[0][1] if ranking else 0.0

    calibration = dataset["calibration_cases"]
    cutoff, correct = choose_cutoff(
        [best_score(case) for case in calibration],
        [case["answer_rule"] != "none" for case in calibration],
    )
    groups: dict[str, list[tuple[str, float]]] = {
        "unanswerable": [], "answerable": [], "answer_removed_by_filter": []
    }
    for case in dataset["cases"]:
        relevant = set(case["relevant_document_ids"])
        filters = case["metadata_filter"] if filtered else {}
        if not relevant:
            group = "unanswerable"
        elif relevant & corpus.candidate_ids(filters):
            group = "answerable"
        else:
            group = "answer_removed_by_filter"
        groups[group].append((case["case_id"], best_score(case)))

    return {
        "signal": "best cosine similarity" if signal == "vector" else "best BM25 score",
        "applies_to": ["vector", "hybrid"] if signal == "vector" else ["bm25"],
        "filtered": filtered,
        "cutoff": round(cutoff, 6),
        "calibration_correct": correct,
        "calibration_cases": len(calibration),
        **{
            name: {
                "cases": len(items),
                "refused": [case_id for case_id, score in items if score < cutoff],
                "best_scores": {case_id: round(score, 6) for case_id, score in items},
            }
            for name, items in groups.items()
        },
    }


# --- The whole experiment ---


def case_groups(
    cases: list[dict[str, Any]], small_pool_ids: set[str]
) -> dict[str, Callable[[dict[str, Any]], bool]]:
    def answerable(case: dict[str, Any]) -> bool:
        return case["answer_rule"] != "none"

    groups: dict[str, Callable[[dict[str, Any]], bool]] = {
        "all_answerable": answerable,
        "filter_keeps_answer": lambda case: case["filter_effect"] == "keeps_answer",
        "filter_removes_answer": lambda case: case["filter_effect"] == "removes_answer",
        # When the filter leaves K documents or fewer, top-K results say little
        # about ranking. Unfiltered runs use the same split, for a fair comparison.
        "filter_leaves_more_than_k": lambda case: answerable(case)
        and case["case_id"] not in small_pool_ids,
        "filter_leaves_k_or_fewer": lambda case: answerable(case)
        and case["case_id"] in small_pool_ids,
    }
    for category in dict.fromkeys(case["category"] for case in cases if answerable(case)):
        groups[f"category:{category}"] = lambda case, name=category: case["category"] == name
    return groups


def run_configurations(
    corpus: Corpus,
    dataset: dict[str, Any],
    query_vectors: dict[str, list[float]],
    methods: Sequence[str] = METHODS,
) -> dict[str, Any]:
    cases, k = dataset["cases"], dataset["k"]
    small_pool_ids = {
        case["case_id"]
        for case in cases
        if len(corpus.candidate_ids(case["metadata_filter"])) <= k
    }
    configurations = {}
    for method in methods:
        for filtered in (False, True):
            results = [
                evaluate_case(corpus, case, query_vectors[case["case_id"]], method, filtered, k)
                for case in cases
            ]
            metrics = {}
            for name, belongs in case_groups(cases, small_pool_ids).items():
                chosen = [(c, r) for c, r in zip(cases, results, strict=True) if belongs(c)]
                if chosen:
                    metrics[name] = summarize([c for c, _ in chosen], [r for _, r in chosen], k)
            configurations[f"{method}{'_filtered' if filtered else ''}"] = {
                "method": method,
                "filtered": filtered,
                "metrics": metrics,
                "outcomes": dict(sorted(Counter(r["outcome"] for r in results).items())),
                "cases": results,
            }
    return configurations


def run_experiment(dataset: dict[str, Any], vectors: dict[str, Any]) -> dict[str, Any]:
    documents, k = dataset["documents"], dataset["k"]
    document_vectors, query_vectors = vectors["documents"], vectors["queries"]
    corpus = Corpus(documents, document_vectors)
    configurations = run_configurations(corpus, dataset, query_vectors)

    def paired(before: str, after: str) -> dict[str, Any]:
        return compare(configurations[before]["cases"], configurations[after]["cases"], k)

    comparisons = {
        f"{before}_to_{after}": paired(before, after)
        for before, after in (
            ("vector", "hybrid"),
            ("bm25", "hybrid"),
            ("vector", "bm25"),
            ("vector_filtered", "hybrid_filtered"),
            ("bm25_filtered", "hybrid_filtered"),
            ("vector_filtered", "bm25_filtered"),
            *((method, f"{method}_filtered") for method in METHODS),
        )
    }

    stop_word_corpus = Corpus(documents, document_vectors, without_stop_words)
    stop_word_runs = run_configurations(
        stop_word_corpus, dataset, query_vectors, ("bm25", "hybrid")
    )
    return {
        "configurations": configurations,
        "comparisons": comparisons,
        "abstention": [
            evaluate_abstention(corpus, dataset, query_vectors, signal, filtered)
            for signal in ("vector", "bm25")
            for filtered in (False, True)
        ],
        "stop_word_experiment": {
            "note": "Separate from the main comparison. Only BM25's text changes.",
            "configurations": stop_word_runs,
            "comparisons": {
                f"{name}_to_{name}_without_stop_words": compare(
                    configurations[name]["cases"], run["cases"], k
                )
                for name, run in stop_word_runs.items()
            },
        },
    }


def load_and_run() -> dict[str, Any]:
    dataset_bytes, vectors_bytes = DATASET_PATH.read_bytes(), VECTORS_PATH.read_bytes()
    dataset, vectors = json.loads(dataset_bytes), json.loads(vectors_bytes)
    dataset_hash = sha256(dataset_bytes).hexdigest()
    if vectors["dataset_sha256"] != dataset_hash:
        raise ValueError("the saved embeddings were made from a different dataset")
    index = HybridSearchIndex()
    return {
        "description": "Real embeddings of fictional documents. Not a production benchmark.",
        "dataset_sha256": dataset_hash,
        "vectors_sha256": sha256(vectors_bytes).hexdigest(),
        "embedding_model": vectors["model"],
        "settings": {
            "k": dataset["k"],
            "rrf_k": index.rrf_k,
            "bm25_k1": index.bm25_k1,
            "bm25_b": index.bm25_b,
            "tie_break": "document_id, alphabetical",
        },
        **run_experiment(dataset, vectors),
    }


def differences(saved: Any, current: Any, path: str = "results") -> list[str]:
    """Compare exactly, except for tiny rounding differences in decimals."""
    if isinstance(saved, dict) and isinstance(current, dict):
        keys = dict.fromkeys([*saved, *current])
        return [
            line
            for key in keys
            for line in (
                differences(saved[key], current[key], f"{path}.{key}")
                if key in saved and key in current
                else [f"{path}.{key} was added or removed"]
            )
        ]
    if isinstance(saved, list) and isinstance(current, list) and len(saved) == len(current):
        return [
            line
            for number, (a, b) in enumerate(zip(saved, current))
            for line in differences(a, b, f"{path}[{number}]")
        ]
    if isinstance(saved, float) and isinstance(current, (int, float)):
        same = isclose(saved, current, rel_tol=0, abs_tol=2e-6)
    else:
        same = saved == current
    return [] if same else [f"{path}: saved {saved!r}, now {current!r}"]


def format_results(value: Any, indent: str = "") -> str:
    """Write JSON with one question or one group of metrics per line."""
    nested = isinstance(value, (dict, list)) and any(
        isinstance(item, (dict, list)) and item
        for item in (value.values() if isinstance(value, dict) else value)
    )
    if not nested or (isinstance(value, dict) and "case_id" in value):
        return json.dumps(value, ensure_ascii=False)
    inner = indent + " "
    if isinstance(value, dict):
        lines = [f"{json.dumps(k)}: {format_results(v, inner)}" for k, v in value.items()]
        return "{\n" + ",\n".join(inner + line for line in lines) + f"\n{indent}}}"
    lines = [format_results(item, inner) for item in value]
    return "[\n" + ",\n".join(inner + line for line in lines) + f"\n{indent}]"


def print_summary(results: dict[str, Any]) -> None:
    print(f"{'configuration':<18}{'hit@1':>8}{'hit@3':>8}{'MRR@3':>8}")
    for name, run in results["configurations"].items():
        metrics = run["metrics"]["all_answerable"]
        total = metrics["cases"]
        print(
            f"{name:<18}{metrics['hits_at_1']:>5}/{total}{metrics['hits_at_k']:>5}/{total}"
            f"{metrics['mrr_at_k']:>8.3f}"
        )
    print("\nQuestions that need several documents:")
    print(f"{'configuration':<18}{'recall@3':>9}{'all found':>11}")
    for name, run in results["configurations"].items():
        metrics = run["metrics"]["all_answerable"]
        print(
            f"{name:<18}{metrics['recall_at_k']:>9.3f}"
            f"{metrics['complete_answers_at_k']:>9}/{metrics['multi_document_cases']}"
        )
    print("\nReturning nothing, with a cut-off chosen on separate calibration questions:")
    for item in results["abstention"]:
        no_answer, answer = item["unanswerable"], item["answerable"]
        print(
            f"  {item['signal']}{', filtered' if item['filtered'] else ''}: correctly refused "
            f"{len(no_answer['refused'])}/{no_answer['cases']}, wrongly refused "
            f"{len(answer['refused'])}/{answer['cases']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval methods.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="save the results file")
    action.add_argument("--check", action="store_true", help="fail if results changed")
    args = parser.parse_args()

    results = load_and_run()
    if args.write:
        RESULTS_PATH.write_text(format_results(results) + "\n", encoding="utf-8")
    if args.check:
        saved = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        changed = differences(saved, json.loads(json.dumps(results)))
        if changed:
            shown = "\n".join(changed[:20])
            raise SystemExit(f"{len(changed)} recorded values changed:\n{shown}")
        print("evaluation results match the recorded run\n")
    print_summary(results)


if __name__ == "__main__":
    main()
