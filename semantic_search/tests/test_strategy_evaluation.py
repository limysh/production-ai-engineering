import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import RetrievalCase, evaluate_retrieval
from hybrid import HybridSearchIndex
from strategy_evaluation import (
    DATASET_PATH,
    METHODS,
    RESULTS_PATH,
    Corpus,
    answer_is_tied,
    choose_cutoff,
    compare,
    diagnose,
    differences,
    evaluate_case,
    first_relevant_rank,
    format_results,
    recall_at_k,
    run_experiment,
    summarize,
    without_stop_words,
)


def document(item, text, status="current"):
    return {"document_id": item, "text": text, "metadata": {"status": status}}


def question(item, text, relevant, rule="any", distractors=(), filters=None):
    return {
        "case_id": item,
        "category": "none" if rule == "none" else "toy",
        "query_text": text,
        "answer_rule": rule,
        "relevant_document_ids": list(relevant),
        "distractor_document_ids": list(distractors),
        "metadata_filter": filters or {"status": "current"},
        "filter_effect": "not_applicable" if rule == "none" else "keeps_answer",
    }


DOCUMENTS = [
    document("dog", "Dogs may travel in a crate"),
    document("fee", "A crate has a fee"),
    document("old", "Dogs may not travel", status="archived"),
    document("ski", "Skis go in the hold"),
]
DOCUMENT_VECTORS = {
    "dog": [1.0, 0.0, 0.0],
    "fee": [0.8, 0.6, 0.0],
    "old": [0.99, 0.1, 0.0],
    "ski": [0.0, 0.0, 1.0],
}


def outcome(rank, recall=None):
    return {"case_id": "q", "first_relevant_rank": rank, "recall_at_k": recall}


class MetricTests(unittest.TestCase):
    def test_first_relevant_rank_uses_the_best_of_several_answers(self):
        self.assertEqual(2, first_relevant_rank(["a", "b", "c"], {"c", "b"}))
        self.assertIsNone(first_relevant_rank(["a"], {"b"}))

    def test_recall_counts_every_required_document_in_the_top_k(self):
        self.assertEqual(0.5, recall_at_k(["a", "b", "c", "d"], {"a", "d"}, 3))
        self.assertEqual(1.0, recall_at_k(["a", "d"], {"a", "d"}, 3))

    def test_recall_rejects_a_question_without_an_answer(self):
        with self.assertRaises(ValueError):
            recall_at_k(["a"], set(), 3)

    def test_summary_matches_hand_calculated_values(self):
        cases = [question(str(n), "q", ["a"]) for n in range(4)]
        cases[3]["answer_rule"] = "all"
        results = [
            {
                **outcome(rank, recall),
                "distractor_ahead": False,
                "answer_tied": False,
                "answer_in_small_pool": False,
                "top_k_guaranteed": False,
            }
            for rank, recall in ((1, None), (3, None), (4, None), (None, 0.0))
        ]

        metrics = summarize(cases, results, 3)

        self.assertEqual(0.25, metrics["hit_rate_at_1"])
        self.assertEqual(0.5, metrics["hit_rate_at_k"])
        self.assertAlmostEqual((1 + 1 / 3) / 4, metrics["mrr_at_k"])
        self.assertEqual((1, 0.0), (metrics["multi_document_cases"], metrics["recall_at_k"]))

    def test_partial_evidence_counts_as_a_hit_but_not_as_complete(self):
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        case = question("1", "crate", ["dog", "ski"], rule="all", filters={})
        partial = evaluate_case(corpus, case, [1.0, 0.1, 0.0], "vector", False, 3)
        metrics = summarize([case], [partial], 3)

        self.assertEqual(1, metrics["hits_at_k"])
        self.assertEqual(0.5, metrics["recall_at_k"])
        self.assertEqual(0, metrics["complete_answers_at_k"])

    def test_averages_have_the_same_digits_on_every_python_version(self):
        cases = [question(str(n), "q", ["a"]) for n in range(10)]
        result = {
            **outcome(3), "distractor_ahead": False, "answer_tied": False,
            "answer_in_small_pool": False, "top_k_guaranteed": False,
        }
        # Ten additions of 1/3 drift with plain addition.
        self.assertEqual(1 / 3, summarize(cases, [result] * 10, 3)["mrr_at_k"])

    def test_summary_rejects_unanswerable_questions(self):
        with self.assertRaisesRegex(ValueError, "no ranking metrics"):
            summarize([question("n", "q", [], rule="none")], [{}], 3)

    def test_metrics_agree_with_the_existing_evaluator(self):
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        cases = [question("1", "crate", ["fee"]), question("2", "skis", ["ski"])]
        vectors = [[1.0, 0.1, 0.0], [0.0, 0.1, 1.0]]
        results = [
            evaluate_case(corpus, case, vector, "vector", True, 3)
            for case, vector in zip(cases, vectors)
        ]
        existing = evaluate_retrieval(
            corpus.vector_index,
            [
                RetrievalCase(
                    case["case_id"],
                    vector,
                    frozenset(case["relevant_document_ids"]),
                    case["metadata_filter"],
                )
                for case, vector in zip(cases, vectors)
            ],
            k=3,
        )

        metrics = summarize(cases, results, 3)

        self.assertEqual(existing.hit_rate_at_k, metrics["hit_rate_at_k"])
        self.assertEqual(existing.mean_reciprocal_rank, metrics["mrr_at_k"])


class DiagnosisTests(unittest.TestCase):
    def test_each_kind_of_failure_has_its_own_name(self):
        expected = {
            "no_candidates": ({"a"}, set(), None, 0),
            "answer_removed_by_filter": ({"a"}, {"b"}, None, 1),
            "answer_not_matched": ({"a"}, {"a", "b"}, None, 1),
            "answer_below_top_k": ({"a"}, {"a", "b"}, 4, 5),
            "answer_in_top_k": ({"a"}, {"a", "b"}, 3, 5),
            "answer_first": ({"a"}, {"a", "b"}, 1, 2),
            "unanswerable_returned_results": (set(), {"b"}, None, 1),
            "unanswerable_returned_nothing": (set(), {"b"}, None, 0),
        }
        for name, arguments in expected.items():
            with self.subTest(name):
                self.assertEqual(name, diagnose(*arguments, 3))

    def test_every_method_reports_filter_failures_separately(self):
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        removed = question("1", "dogs", ["old"])
        empty = question("2", "dogs", ["dog"], filters={"status": "draft"})
        for method in METHODS:
            with self.subTest(method):
                run = lambda case, on: evaluate_case(
                    corpus, case, [1.0, 0.1, 0.0], method, on, 3
                )["outcome"]
                self.assertEqual("answer_removed_by_filter", run(removed, True))
                self.assertNotEqual("answer_removed_by_filter", run(removed, False))
                self.assertEqual("no_candidates", run(empty, True))

    def test_vector_and_hybrid_search_always_return_something(self):
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        case = question("n", "quantum entanglement", [], rule="none")
        found = {
            method: evaluate_case(corpus, case, [0.1, 0.1, 0.1], method, True, 3)["outcome"]
            for method in METHODS
        }
        self.assertEqual("unanswerable_returned_results", found["vector"])
        self.assertEqual("unanswerable_returned_results", found["hybrid"])
        self.assertEqual("unanswerable_returned_nothing", found["bm25"])

    def test_small_pool_guarantees_a_result_only_when_every_candidate_is_ranked(self):
        # The right document is one of three candidates but shares no word.
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        case = question("1", "snowboard", ["ski"])
        for method, outcome_name, guaranteed in (
            ("vector", "answer_in_top_k", True),
            ("hybrid", "answer_in_top_k", True),
            ("bm25", "answer_not_matched", False),
        ):
            with self.subTest(method):
                result = evaluate_case(corpus, case, [1.0, 0.0, 0.0], method, True, 3)
                self.assertEqual(3, result["candidates"])
                self.assertTrue(result["answer_in_small_pool"])
                self.assertEqual(guaranteed, result["top_k_guaranteed"])
                self.assertEqual(outcome_name, result["outcome"])

    def test_large_pool_or_missing_answer_is_never_a_small_pool_answer(self):
        corpus = Corpus(DOCUMENTS, DOCUMENT_VECTORS)
        removed = question("1", "dogs", ["old"])
        for filtered, candidates in ((False, 4), (True, 3)):
            result = evaluate_case(corpus, removed, [1.0, 0.0, 0.0], "vector", filtered, 3)
            self.assertEqual(candidates, result["candidates"])
            self.assertFalse(result["answer_in_small_pool"])
            self.assertFalse(result["top_k_guaranteed"])

    def test_small_filtered_pools_are_summarized_separately(self):
        dataset = {
            "k": 3,
            "documents": [*DOCUMENTS, document("cat", "Cats need a carrier")],
            "calibration_cases": [question("c", "dogs", ["dog"])],
            "cases": [
                question("wide", "skis", ["ski"]),
                question("narrow", "dogs", ["old"], filters={"status": "archived"}),
            ],
        }
        vectors = {
            "documents": {**DOCUMENT_VECTORS, "cat": [0.0, 1.0, 0.0]},
            "queries": {name: [1.0, 0.0, 0.0] for name in ("c", "wide", "narrow")},
        }

        for run in run_experiment(dataset, vectors)["configurations"].values():
            self.assertEqual(1, run["metrics"]["filter_leaves_more_than_k"]["cases"])
            self.assertEqual(1, run["metrics"]["filter_leaves_k_or_fewer"]["cases"])


class TieTests(unittest.TestCase):
    def test_tie_with_a_wrong_document_is_reported(self):
        self.assertTrue(answer_is_tied([("a", 0.5), ("b", 0.5)], {"a"}))
        self.assertFalse(answer_is_tied([("a", 0.5), ("b", 0.5)], {"a", "b"}))
        self.assertFalse(answer_is_tied([("a", 0.6), ("b", 0.5)], {"a"}))

    def test_equal_hybrid_scores_are_ordered_by_document_id(self):
        # "a" is first by vector and second by BM25. "b" is the reverse.
        index = HybridSearchIndex()
        index.add("b", "crate crate", [0.9, 0.1])
        index.add("a", "crate label", [1.0, 0.0])

        results = index.search("crate", [1.0, 0.0], k=2)

        self.assertEqual(results[0].score, results[1].score)
        self.assertEqual(["a", "b"], [result.document_id for result in results])


class LexicalSearchTests(unittest.TestCase):
    def setUp(self):
        self.index = Corpus(DOCUMENTS, DOCUMENT_VECTORS).hybrid_index

    def test_lexical_order_matches_the_ranks_used_by_hybrid_search(self):
        lexical = self.index.search_lexical("dogs in a crate", k=4)
        hybrid = self.index.search("dogs in a crate", [1.0, 0.0, 0.0], k=4)
        ranks = {result.document_id: result.lexical_rank for result in hybrid}

        self.assertEqual(
            [ranks[result.document_id] for result in lexical],
            list(range(1, len(lexical) + 1)),
        )

    def test_filter_applies_and_unmatched_documents_are_not_returned(self):
        results = self.index.search_lexical("dogs", metadata_filter={"status": "current"})
        self.assertEqual(["dog"], [result.document_id for result in results])
        self.assertEqual([], self.index.search_lexical("quantum"))
        self.assertEqual([], self.index.search_lexical("dogs", metadata_filter={"status": "x"}))

    def test_invalid_requests_are_rejected(self):
        with self.assertRaises(ValueError):
            self.index.search_lexical("  ")
        with self.assertRaises(ValueError):
            self.index.search_lexical("dogs", k=0)

    def test_stop_words_are_removed_without_touching_codes(self):
        self.assertEqual(["GEAR-7", "rules"], without_stop_words("the GEAR-7 rules").split())
        self.assertEqual("-", without_stop_words("to be"))


class ComparisonTests(unittest.TestCase):
    def test_gains_and_losses_are_both_listed(self):
        before = [outcome(2), outcome(1), outcome(5), outcome(1, 0.5)]
        after = [outcome(1), outcome(None), outcome(4), outcome(2, 1.0)]

        changes = compare(before, after, 3)

        self.assertEqual([1], [change["rank_after"] for change in changes["improved"]])
        self.assertEqual([None], [change["rank_after"] for change in changes["regressed"]])
        self.assertEqual([2], [change["rank_after"] for change in changes["mixed"]])
        self.assertEqual(1, changes["unchanged"])

    def test_result_check_allows_rounding_but_not_a_new_ranking(self):
        saved = {"rank": 1, "score": 0.5}
        self.assertEqual([], differences(saved, {"rank": 1, "score": 0.500001}))
        self.assertEqual(1, len(differences(saved, {"rank": 2, "score": 0.5})))
        self.assertEqual(1, len(differences(saved, {"rank": 1, "score": 0.51})))
        self.assertEqual(1, len(differences(saved, {"rank": 1})))


    def test_saved_layout_keeps_every_value(self):
        value = {"a": [{"case_id": "q", "top": [{"score": 0.5}]}], "b": {"c": {}, "d": [1, None]}}
        self.assertEqual(value, json.loads(format_results(value)))


class AbstentionTests(unittest.TestCase):
    def test_cutoff_gets_the_most_calibration_questions_right(self):
        cutoff, correct = choose_cutoff([0.9, 0.7, 0.3, 0.1], [True, True, False, False])
        self.assertEqual((0.5, 4), (cutoff, correct))

    def test_equally_good_cutoffs_use_the_lowest(self):
        cutoff, correct = choose_cutoff([0.9, 0.5, 0.1], [True, False, True])
        self.assertEqual((0.1, 2), (cutoff, correct))

    def test_cutoff_can_refuse_everything(self):
        cutoff, correct = choose_cutoff([0.4, 0.2], [False, False])
        self.assertEqual(2, correct)
        self.assertGreater(cutoff, 0.4)

    def test_evaluation_questions_never_influence_the_cutoff(self):
        calibration = [
            question("c1", "dogs", ["dog"]),
            question("c2", "quantum", [], rule="none"),
        ]
        cases = [question("q1", "dogs", ["dog"]), question("n1", "crate", [], rule="none")]
        base = {"k": 3, "documents": DOCUMENTS, "calibration_cases": calibration}
        vectors = {
            "documents": DOCUMENT_VECTORS,
            "queries": {
                "c1": [1.0, 0.0, 0.0],
                "c2": [0.0, 1.0, 0.0],
                "q1": [1.0, 0.0, 0.0],
                "n1": [0.8, 0.6, 0.0],
            },
        }

        both = run_experiment({**base, "cases": cases}, vectors)["abstention"]
        one = run_experiment({**base, "cases": cases[:1]}, vectors)["abstention"]

        self.assertEqual([a["cutoff"] for a in both], [a["cutoff"] for a in one])
        self.assertEqual([1] * 4, [item["unanswerable"]["cases"] for item in both])


class RecordedResultTests(unittest.TestCase):
    def test_recorded_guarantees_match_what_each_method_returned(self):
        recorded = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        for name, run in recorded["configurations"].items():
            for case in run["cases"]:
                if case.get("top_k_guaranteed"):
                    with self.subTest(f"{name} {case['case_id']}"):
                        self.assertLessEqual(case["first_relevant_rank"], 3)
        bm25 = recorded["configurations"]["bm25_filtered"]["cases"]
        m3 = next(case for case in bm25 if case["case_id"] == "M3")
        self.assertEqual(("answer_not_matched", []), (m3["outcome"], m3["top"]))
        self.assertTrue(m3["answer_in_small_pool"])
        self.assertFalse(m3["top_k_guaranteed"])


class DatasetTests(unittest.TestCase):
    """Check the labels themselves, without running a search."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        cls.metadata = {
            item["document_id"]: item["metadata"] for item in cls.dataset["documents"]
        }
        cls.questions = [*cls.dataset["cases"], *cls.dataset["calibration_cases"]]

    def kept(self, case):
        return {
            item
            for item in case["relevant_document_ids"]
            if case["metadata_filter"].items() <= self.metadata[item].items()
        }

    def test_ids_are_unique_and_labels_point_to_real_documents(self):
        self.assertEqual(len(self.dataset["documents"]), len(self.metadata))
        self.assertEqual(len(self.questions), len({case["case_id"] for case in self.questions}))
        for case in self.questions:
            relevant = set(case["relevant_document_ids"])
            distractors = set(case.get("distractor_document_ids", []))
            self.assertLessEqual(relevant | distractors, set(self.metadata))
            self.assertFalse(relevant & distractors, case["case_id"])

    def test_answer_rules_match_the_number_of_right_documents(self):
        for case in self.questions:
            with self.subTest(case["case_id"]):
                count = len(case["relevant_document_ids"])
                self.assertIn(case["answer_rule"], ("any", "all", "none"))
                self.assertEqual(case["answer_rule"] == "none", count == 0)
                if case["answer_rule"] == "all":
                    self.assertTrue(2 <= count <= self.dataset["k"])

    def test_declared_filter_effect_is_true(self):
        for case in self.dataset["cases"]:
            with self.subTest(case["case_id"]):
                if case["answer_rule"] == "none":
                    self.assertEqual("not_applicable", case["filter_effect"])
                elif case["filter_effect"] == "removes_answer":
                    self.assertFalse(self.kept(case))
                else:
                    self.assertEqual(set(case["relevant_document_ids"]), self.kept(case))

    def test_every_filter_names_where_its_value_comes_from(self):
        for case in self.questions:
            self.assertEqual(set(case["metadata_filter"]), set(case["filter_source"]))

    def test_calibration_questions_are_separate(self):
        texts = {case["query_text"] for case in self.dataset["cases"]}
        for case in self.dataset["calibration_cases"]:
            self.assertNotIn(case["query_text"], texts)


if __name__ == "__main__":
    unittest.main()
