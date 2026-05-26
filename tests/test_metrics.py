"""Pin down the metric implementations. These are the numbers your resume claims —
they need to be right."""
from __future__ import annotations

import math

from legalrag.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_mrr_first_position():
    ranked = ["a", "b", "c"]
    judgments = {"a": 2, "b": 0, "c": 1}
    assert mrr_at_k(ranked, judgments, k=10) == 1.0


def test_mrr_third_position():
    ranked = ["x", "y", "a"]
    judgments = {"a": 1}
    assert mrr_at_k(ranked, judgments, k=10) == 1 / 3


def test_mrr_no_relevant_in_top_k():
    ranked = ["x", "y", "z"]
    judgments = {"a": 1}
    assert mrr_at_k(ranked, judgments, k=10) == 0.0


def test_recall_full():
    ranked = ["a", "b", "c"]
    judgments = {"a": 1, "b": 1, "c": 1}
    assert recall_at_k(ranked, judgments, k=3) == 1.0


def test_recall_partial():
    ranked = ["a", "x"]
    judgments = {"a": 1, "b": 1}
    assert recall_at_k(ranked, judgments, k=2) == 0.5


def test_ndcg_perfect_ranking():
    ranked = ["a", "b", "c"]
    judgments = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(ranked, judgments, k=3) == 1.0


def test_ndcg_reversed_ranking_is_worse():
    ideal = {"a": 2, "b": 1, "c": 0}
    perfect = ndcg_at_k(["a", "b", "c"], ideal, k=3)
    reversed_ = ndcg_at_k(["c", "b", "a"], ideal, k=3)
    assert reversed_ < perfect


def test_ndcg_empty_judgments():
    assert ndcg_at_k(["a", "b"], {}, k=3) == 0.0


def test_ndcg_matches_hand_computation():
    # rank 1: grade 2 -> gain 3, discount log2(2)=1   -> 3.0
    # rank 2: grade 1 -> gain 1, discount log2(3)=1.585 -> 0.6309
    # rank 3: grade 0 -> gain 0 -> 0
    # dcg = 3.6309
    # ideal same as actual here so ndcg = 1.0
    ranked = ["a", "b", "c"]
    judgments = {"a": 2, "b": 1, "c": 0}
    expected_dcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3) + 0
    from legalrag.eval.metrics import dcg_at_k
    assert abs(dcg_at_k([2, 1, 0], 3) - expected_dcg) < 1e-9
    assert ndcg_at_k(ranked, judgments, k=3) == 1.0
