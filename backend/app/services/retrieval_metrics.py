"""Deterministic information retrieval metrics (MRR, Recall@K, Hit@K) for eval cases."""

from collections.abc import Sequence

from app.models.eval_run import EvalCaseRetrievalResult


def _dedupe_non_empty(values: Sequence[str]) -> list[str]:
    """Trim whitespace, drop blank entries, and deduplicate while preserving rank order."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        normalized.append(cleaned)
    return normalized


def evaluate_case_retrieval(
    expected_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    *,
    top_k: int,
) -> tuple[dict[str, float], EvalCaseRetrievalResult | None]:
    """Compute MRR, Recall@K, Recall@1/3/5/10, and hit diagnostics against golden chunk IDs.

    Returns ``({}, None)`` when ``expected_chunk_ids`` has no ground-truth IDs so
    unannotated cases are not penalized in run-level retrieval averages.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    expected = _dedupe_non_empty(expected_chunk_ids)
    if not expected:
        return {}, None

    retrieved = _dedupe_non_empty(retrieved_chunk_ids)[:top_k]
    expected_set = set(expected)

    first_hit_rank = next(
        (rank for rank, chunk_id in enumerate(retrieved, start=1) if chunk_id in expected_set),
        None,
    )
    mrr = round(1.0 / first_hit_rank, 4) if first_hit_rank is not None else 0.0

    matched_chunk_ids = [chunk_id for chunk_id in retrieved if chunk_id in expected_set]
    matched_set = set(matched_chunk_ids)
    missed_chunk_ids = [chunk_id for chunk_id in expected if chunk_id not in matched_set]

    def _recall_at(cutoff: int) -> float:
        hits = sum(1 for chunk_id in retrieved[:cutoff] if chunk_id in expected_set)
        return round(hits / len(expected_set), 4)

    recall_at_k = _recall_at(top_k)
    recall_at_1 = _recall_at(1)
    recall_at_3 = _recall_at(3) if top_k >= 3 else None
    recall_at_5 = _recall_at(5) if top_k >= 5 else None
    recall_at_10 = _recall_at(10) if top_k >= 10 else None
    hit_at_k = 1.0 if matched_chunk_ids else 0.0
    precision_at_k = round(len(matched_chunk_ids) / len(retrieved), 4) if retrieved else 0.0

    scores: dict[str, float] = {
        "mrr": mrr,
        "recall_at_k": recall_at_k,
        "recall_at_1": recall_at_1,
        "hit_at_k": hit_at_k,
    }
    if recall_at_3 is not None:
        scores["recall_at_3"] = recall_at_3
    if recall_at_5 is not None:
        scores["recall_at_5"] = recall_at_5
    if recall_at_10 is not None:
        scores["recall_at_10"] = recall_at_10

    detail = EvalCaseRetrievalResult(
        k=top_k,
        mrr=mrr,
        recall_at_k=recall_at_k,
        recall_at_1=recall_at_1,
        recall_at_3=recall_at_3,
        recall_at_5=recall_at_5,
        recall_at_10=recall_at_10,
        hit_at_k=hit_at_k,
        precision_at_k=precision_at_k,
        first_hit_rank=first_hit_rank,
        matched_chunk_ids=matched_chunk_ids,
        missed_chunk_ids=missed_chunk_ids,
        expected_count=len(expected),
        retrieved_count=len(retrieved),
    )
    return scores, detail
