
import pytest

from src.rag.evaluation import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
)


def test_precision_at_k():
    assert precision_at_k(["A", "B", "C", "D"], ["A", "C"], 4) == 0.5


def test_recall_at_k():
    assert recall_at_k(["A", "B", "C"], ["A", "C", "D"], 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(["A", "B", "C"], ["C"]) == pytest.approx(1 / 3)


def test_no_relevant_result():
    assert reciprocal_rank(["A", "B"], ["C"]) == 0.0


def test_mean_reciprocal_rank():
    retrieved = [["A", "B"], ["D", "E"], ["G", "H"]]
    relevant = [["B"], ["D"], ["Z"]]
    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)


def test_empty_relevant_results():
    assert precision_at_k(["A", "B"], [], 2) == 0.0
    assert recall_at_k(["A", "B"], [], 2) == 0.0


def test_duplicate_results():
    assert precision_at_k(["A", "A", "B"], ["A"], 3) == pytest.approx(1 / 3)


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["A"], ["A"], 0)


def test_mismatched_query_counts():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["A"], ["B"]], [["A"]])


def test_empty_queries():
    assert mean_reciprocal_rank([], []) == 0.0
