"""Run-to-run diff computation highlighting improved and regressed evaluation test cases."""

from app.models.eval_run import (
    EvalCaseDiffItem,
    EvalCaseDiffStatus,
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunDiffCounts,
    EvalRunDiffResponse,
    EvalRunDiffSummaryMeta,
    EvalRunRecord,
)
from app.services.eval_run_store import compute_metric_deltas

_SCORE_EPSILON = 1e-6

_PREFERRED_METRIC_ORDER: tuple[str, ...] = (
    "judge_overall",
    "faithfulness",
    "answer_relevance",
    "context_recall",
    "mrr",
    "recall_at_k",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "hit_at_k",
    "precision_at_k",
)

_CHANGE_PRIORITY: dict[EvalCaseDiffStatus, int] = {
    EvalCaseDiffStatus.REGRESSED: 0,
    EvalCaseDiffStatus.MIXED: 1,
    EvalCaseDiffStatus.IMPROVED: 2,
    EvalCaseDiffStatus.ADDED: 3,
    EvalCaseDiffStatus.REMOVED: 4,
    EvalCaseDiffStatus.UNCHANGED: 5,
}


def _to_run_summary(run: EvalRunRecord) -> EvalRunDiffSummaryMeta:
    return EvalRunDiffSummaryMeta(
        run_id=run.id,
        name=run.name,
        corpus_id=run.corpus_id,
        dataset_id=run.dataset_id,
        model=run.model,
        provider=run.provider,
        status=run.status,
        total_cases=run.total_cases,
        completed_cases=run.completed_cases,
        failed_cases=run.failed_cases,
        metrics=dict(run.metrics),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


def _compute_net_score_delta(score_deltas: dict[str, float]) -> float | None:
    if not score_deltas:
        return None
    constituents = {"faithfulness", "answer_relevance", "context_recall"}
    if "judge_overall" in score_deltas and any(k in score_deltas for k in constituents):
        keys = [k for k in score_deltas if k != "judge_overall"]
    else:
        keys = list(score_deltas.keys())
    if not keys:
        return None
    return round(sum(score_deltas[k] for k in keys) / len(keys), 6)


def _classify_matched_case(
    base_case: EvalCaseResult,
    target_case: EvalCaseResult,
    *,
    primary_metric: str | None,
) -> tuple[EvalCaseDiffStatus, str, dict[str, float], list[str], list[str], float | None]:
    score_deltas, regressed_metrics, improved_metrics = compute_metric_deltas(
        target_case.scores,
        base_case.scores,
    )
    net_delta = _compute_net_score_delta(score_deltas)

    if (
        base_case.status == EvalCaseStatus.COMPLETED
        and target_case.status == EvalCaseStatus.FAILED
    ):
        return (
            EvalCaseDiffStatus.REGRESSED,
            "Case failed in target run",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            -1.0,
        )
    if (
        base_case.status == EvalCaseStatus.FAILED
        and target_case.status == EvalCaseStatus.COMPLETED
    ):
        return (
            EvalCaseDiffStatus.IMPROVED,
            "Case recovered from failure",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            1.0,
        )
    if (
        base_case.status == EvalCaseStatus.FAILED
        and target_case.status == EvalCaseStatus.FAILED
    ):
        return (
            EvalCaseDiffStatus.UNCHANGED,
            "Failed in both runs",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            0.0,
        )

    if primary_metric is not None:
        if primary_metric not in score_deltas:
            return (
                EvalCaseDiffStatus.UNCHANGED,
                f"Metric '{primary_metric}' unavailable in both runs",
                score_deltas,
                improved_metrics,
                regressed_metrics,
                None,
            )
        metric_delta = score_deltas[primary_metric]
        if metric_delta > _SCORE_EPSILON:
            return (
                EvalCaseDiffStatus.IMPROVED,
                f"{primary_metric} improved ({metric_delta:+.3f})",
                score_deltas,
                improved_metrics,
                regressed_metrics,
                metric_delta,
            )
        if metric_delta < -_SCORE_EPSILON:
            return (
                EvalCaseDiffStatus.REGRESSED,
                f"{primary_metric} regressed ({metric_delta:+.3f})",
                score_deltas,
                improved_metrics,
                regressed_metrics,
                metric_delta,
            )
        return (
            EvalCaseDiffStatus.UNCHANGED,
            f"No change in {primary_metric}",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            0.0,
        )

    if improved_metrics and not regressed_metrics:
        return (
            EvalCaseDiffStatus.IMPROVED,
            f"Improved on {', '.join(improved_metrics)}",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            net_delta,
        )
    if regressed_metrics and not improved_metrics:
        return (
            EvalCaseDiffStatus.REGRESSED,
            f"Regressed on {', '.join(regressed_metrics)}",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            net_delta,
        )
    if improved_metrics and regressed_metrics:
        return (
            EvalCaseDiffStatus.MIXED,
            f"Improved {', '.join(improved_metrics)}; regressed {', '.join(regressed_metrics)}",
            score_deltas,
            improved_metrics,
            regressed_metrics,
            net_delta,
        )
    return (
        EvalCaseDiffStatus.UNCHANGED,
        "Scores unchanged",
        score_deltas,
        improved_metrics,
        regressed_metrics,
        net_delta,
    )


def _diff_sort_key(indexed_item: tuple[int, EvalCaseDiffItem]) -> tuple[int, float, int]:
    idx, item = indexed_item
    priority = _CHANGE_PRIORITY[item.change_status]
    delta = item.net_score_delta if item.net_score_delta is not None else 0.0
    if item.change_status in {EvalCaseDiffStatus.REGRESSED, EvalCaseDiffStatus.MIXED}:
        return (priority, delta, idx)
    if item.change_status == EvalCaseDiffStatus.IMPROVED:
        return (priority, -delta, idx)
    return (priority, 0.0, idx)


def build_eval_run_diff(
    base_run: EvalRunRecord,
    target_run: EvalRunRecord,
    *,
    primary_metric: str | None = None,
    change_filter: EvalCaseDiffStatus | None = None,
) -> EvalRunDiffResponse:
    """Compute a structured run-to-run diff highlighting improved and regressed cases."""
    cleaned_metric = primary_metric.strip() if primary_metric else None
    if cleaned_metric == "":
        cleaned_metric = None

    metric_deltas, regressed_metrics, improved_metrics = compute_metric_deltas(
        target_run.metrics,
        base_run.metrics,
    )

    base_by_id: dict[str, EvalCaseResult] = {c.case_id: c for c in base_run.case_results}
    target_by_id: dict[str, EvalCaseResult] = {c.case_id: c for c in target_run.case_results}

    ordered_case_ids: list[str] = [c.case_id for c in target_run.case_results]
    seen_ids = set(ordered_case_ids)
    for base_item in base_run.case_results:
        if base_item.case_id not in seen_ids:
            ordered_case_ids.append(base_item.case_id)
            seen_ids.add(base_item.case_id)

    all_score_keys: set[str] = set()
    for case in (*base_run.case_results, *target_run.case_results):
        all_score_keys.update(case.scores.keys())
    available_metrics = [m for m in _PREFERRED_METRIC_ORDER if m in all_score_keys] + sorted(
        all_score_keys - set(_PREFERRED_METRIC_ORDER)
    )

    diff_items: list[EvalCaseDiffItem] = []
    counts = EvalRunDiffCounts(total_cases=len(ordered_case_ids))

    for case_id in ordered_case_ids:
        base_case = base_by_id.get(case_id)
        target_case = target_by_id.get(case_id)

        if base_case is not None and target_case is not None:
            counts.matched_cases += 1
            (
                change_status,
                change_reason,
                score_deltas,
                case_improved,
                case_regressed,
                net_delta,
            ) = _classify_matched_case(
                base_case,
                target_case,
                primary_metric=cleaned_metric,
            )
            if change_status == EvalCaseDiffStatus.IMPROVED:
                counts.improved_cases += 1
            elif change_status == EvalCaseDiffStatus.REGRESSED:
                counts.regressed_cases += 1
            elif change_status == EvalCaseDiffStatus.MIXED:
                counts.mixed_cases += 1
            else:
                counts.unchanged_cases += 1

            cost_delta = (
                round(target_case.cost_usd - base_case.cost_usd, 6)
                if base_case.cost_usd is not None and target_case.cost_usd is not None
                else None
            )
            diff_items.append(
                EvalCaseDiffItem(
                    case_id=case_id,
                    question=target_case.question or base_case.question,
                    expected_answer=target_case.expected_answer or base_case.expected_answer,
                    change_status=change_status,
                    change_reason=change_reason,
                    base_status=base_case.status,
                    target_status=target_case.status,
                    base_answer=base_case.generated_answer,
                    target_answer=target_case.generated_answer,
                    base_error=base_case.error,
                    target_error=target_case.error,
                    base_scores=dict(base_case.scores),
                    target_scores=dict(target_case.scores),
                    score_deltas=score_deltas,
                    net_score_delta=net_delta,
                    improved_metrics=case_improved,
                    regressed_metrics=case_regressed,
                    base_latency_ms=base_case.latency_ms,
                    target_latency_ms=target_case.latency_ms,
                    latency_delta_ms=round(target_case.latency_ms - base_case.latency_ms, 2),
                    base_tokens=base_case.total_tokens,
                    target_tokens=target_case.total_tokens,
                    tokens_delta=target_case.total_tokens - base_case.total_tokens,
                    base_cost_usd=base_case.cost_usd,
                    target_cost_usd=target_case.cost_usd,
                    cost_delta_usd=cost_delta,
                    base_cited_indices=list(base_case.cited_indices),
                    target_cited_indices=list(target_case.cited_indices),
                    base_retrieved_chunk_ids=list(base_case.retrieved_chunk_ids),
                    target_retrieved_chunk_ids=list(target_case.retrieved_chunk_ids),
                    base_judge=base_case.judge,
                    target_judge=target_case.judge,
                    base_retrieval=base_case.retrieval,
                    target_retrieval=target_case.retrieval,
                )
            )
        elif target_case is not None:
            counts.added_cases += 1
            diff_items.append(
                EvalCaseDiffItem(
                    case_id=case_id,
                    question=target_case.question,
                    expected_answer=target_case.expected_answer,
                    change_status=EvalCaseDiffStatus.ADDED,
                    change_reason="Only present in target run",
                    base_status=None,
                    target_status=target_case.status,
                    base_answer=None,
                    target_answer=target_case.generated_answer,
                    base_error=None,
                    target_error=target_case.error,
                    base_scores={},
                    target_scores=dict(target_case.scores),
                    score_deltas={},
                    net_score_delta=None,
                    base_latency_ms=None,
                    target_latency_ms=target_case.latency_ms,
                    base_tokens=None,
                    target_tokens=target_case.total_tokens,
                    base_cost_usd=None,
                    target_cost_usd=target_case.cost_usd,
                    target_cited_indices=list(target_case.cited_indices),
                    target_retrieved_chunk_ids=list(target_case.retrieved_chunk_ids),
                    target_judge=target_case.judge,
                    target_retrieval=target_case.retrieval,
                )
            )
        elif base_case is not None:
            counts.removed_cases += 1
            diff_items.append(
                EvalCaseDiffItem(
                    case_id=case_id,
                    question=base_case.question,
                    expected_answer=base_case.expected_answer,
                    change_status=EvalCaseDiffStatus.REMOVED,
                    change_reason="Only present in base run",
                    base_status=base_case.status,
                    target_status=None,
                    base_answer=base_case.generated_answer,
                    target_answer=None,
                    base_error=base_case.error,
                    target_error=None,
                    base_scores=dict(base_case.scores),
                    target_scores={},
                    score_deltas={},
                    net_score_delta=None,
                    base_latency_ms=base_case.latency_ms,
                    target_latency_ms=None,
                    base_tokens=base_case.total_tokens,
                    target_tokens=None,
                    base_cost_usd=base_case.cost_usd,
                    target_cost_usd=None,
                    base_cited_indices=list(base_case.cited_indices),
                    base_retrieved_chunk_ids=list(base_case.retrieved_chunk_ids),
                    base_judge=base_case.judge,
                    base_retrieval=base_case.retrieval,
                )
            )

    sorted_items = [
        item for _, item in sorted(enumerate(diff_items), key=_diff_sort_key)
    ]
    if change_filter is not None:
        sorted_items = [item for item in sorted_items if item.change_status == change_filter]

    return EvalRunDiffResponse(
        base_run=_to_run_summary(base_run),
        target_run=_to_run_summary(target_run),
        primary_metric=cleaned_metric,
        available_metrics=available_metrics,
        metric_deltas=metric_deltas,
        improved_metrics=improved_metrics,
        regressed_metrics=regressed_metrics,
        counts=counts,
        cases=sorted_items,
    )
