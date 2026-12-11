"""Define document relevance and exact-neighbor agreement as distinct measurements."""

from __future__ import annotations

from collections.abc import Sequence
from math import log2


def retrieval_metrics(
    expected: Sequence[str], retrieved_chunks: Sequence[str], k: int
) -> dict[str, float]:
    """Score unique source documents within the first K retrieved chunks.

    A document receives credit at its first chunk's rank. Later chunks from the same
    source still consume rank positions and cannot contribute another relevant hit.
    Precision uses the requested budget K. Recall uses all labeled relevant documents.
    AP@K uses min(K, relevant count) as denominator. nDCG uses binary relevance.
    """
    relevant = set(expected)
    if k < 1 or not relevant:
        raise ValueError("Document metrics require a positive K and labeled relevant documents.")
    seen: set[str] = set()
    ranks = []
    for rank, source in enumerate(retrieved_chunks[:k], start=1):
        if source in relevant and source not in seen:
            ranks.append(rank)
        seen.add(source)
    ideal = min(k, len(relevant))
    dcg = sum(1 / log2(rank + 1) for rank in ranks)
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, ideal + 1))
    return {
        "hit_at_k": float(bool(ranks)),
        "precision_at_k": len(ranks) / k,
        "recall_at_k": len(ranks) / len(relevant),
        "reciprocal_rank_at_k": 1 / ranks[0] if ranks else 0.0,
        "ndcg_at_k": dcg / ideal_dcg,
        "average_precision_at_k": sum(i / rank for i, rank in enumerate(ranks, 1)) / ideal,
    }


def neighbor_recall(exact: Sequence[int], observed: Sequence[int]) -> float:
    """Measure the fraction of exact top-K chunk IDs also found by a backend.

    A short answer or repeated hit lowers the score. This measure compares search
    implementation fidelity and is independent of human document relevance labels.
    """
    reference = set(exact)
    if not reference:
        raise ValueError("Exact neighbor list cannot be empty.")
    return len(reference.intersection(observed)) / len(reference)
