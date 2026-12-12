
"""Evaluation metrics for ranked RAG retrieval results."""

from typing import Hashable, Iterable


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _unique_in_order(items: Iterable[Hashable]) -> list:
    return list(dict.fromkeys(items))


def precision_at_k(retrieved_ids, relevant_ids, k=5):
    """Calculate Precision@K."""
    _validate_k(k)
    retrieved = _unique_in_order(retrieved_ids)[:k]
    relevant = set(relevant_ids)
    hits = sum(item in relevant for item in retrieved)
    return hits / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """Calculate Recall@K."""
    _validate_k(k)
    retrieved = _unique_in_order(retrieved_ids)[:k]
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    hits = sum(item in relevant for item in retrieved)
    return hits / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """Calculate reciprocal rank of the first relevant result."""
    retrieved = _unique_in_order(retrieved_ids)
    relevant = set(relevant_ids)

    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(retrieved_results, relevant_results):
    """Calculate Mean Reciprocal Rank across multiple queries."""
    retrieved_queries = list(retrieved_results)
    relevant_queries = list(relevant_results)

    if len(retrieved_queries) != len(relevant_queries):
        raise ValueError(
            "Retrieved results and relevant results "
            "must contain the same number of queries"
        )

    if not retrieved_queries:
        return 0.0

    scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(
            retrieved_queries, relevant_queries
        )
    ]

    return sum(scores) / len(scores)
