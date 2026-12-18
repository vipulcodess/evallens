"""Side-by-side OpenRouter model comparison matrix aggregation and pricing service."""

from collections import defaultdict
from collections.abc import Sequence

from app.models.eval_run import (
    ComparisonAggregation,
    ComparisonSortBy,
    CostSource,
    EvalCaseStatus,
    EvalRunRecord,
    EvalRunStatus,
    ModelComparisonMatrixResponse,
    ModelComparisonRow,
    ModelComparisonSummary,
    OpenRouterModelCatalogEntry,
)
from app.services.eval_runner import _mean, _percentile, compute_run_metrics

_PARETO_EPS = 1e-6

OPENROUTER_MODEL_CATALOG: tuple[OpenRouterModelCatalogEntry, ...] = (
    OpenRouterModelCatalogEntry(
        model="openai/gpt-4o-mini",
        label="GPT-4o mini",
        provider_family="OpenAI",
        prompt_cost_per_1m_usd=0.15,
        completion_cost_per_1m_usd=0.60,
        context_window=128000,
    ),
    OpenRouterModelCatalogEntry(
        model="openai/gpt-4o",
        label="GPT-4o",
        provider_family="OpenAI",
        prompt_cost_per_1m_usd=2.50,
        completion_cost_per_1m_usd=10.00,
        context_window=128000,
    ),
    OpenRouterModelCatalogEntry(
        model="anthropic/claude-3.5-haiku",
        label="Claude 3.5 Haiku",
        provider_family="Anthropic",
        prompt_cost_per_1m_usd=0.80,
        completion_cost_per_1m_usd=4.00,
        context_window=200000,
    ),
    OpenRouterModelCatalogEntry(
        model="anthropic/claude-3.5-sonnet",
        label="Claude 3.5 Sonnet",
        provider_family="Anthropic",
        prompt_cost_per_1m_usd=3.00,
        completion_cost_per_1m_usd=15.00,
        context_window=200000,
    ),
    OpenRouterModelCatalogEntry(
        model="google/gemini-2.5-flash",
        label="Gemini 2.5 Flash",
        provider_family="Google",
        prompt_cost_per_1m_usd=0.15,
        completion_cost_per_1m_usd=0.60,
        context_window=1000000,
    ),
    OpenRouterModelCatalogEntry(
        model="google/gemini-2.5-pro",
        label="Gemini 2.5 Pro",
        provider_family="Google",
        prompt_cost_per_1m_usd=1.25,
        completion_cost_per_1m_usd=10.00,
        context_window=1000000,
    ),
    OpenRouterModelCatalogEntry(
        model="meta-llama/llama-3.3-70b-instruct",
        label="Llama 3.3 70B Instruct",
        provider_family="Meta",
        prompt_cost_per_1m_usd=0.12,
        completion_cost_per_1m_usd=0.30,
        context_window=131072,
    ),
    OpenRouterModelCatalogEntry(
        model="deepseek/deepseek-chat",
        label="DeepSeek V3",
        provider_family="DeepSeek",
        prompt_cost_per_1m_usd=0.14,
        completion_cost_per_1m_usd=0.28,
        context_window=64000,
    ),
    OpenRouterModelCatalogEntry(
        model="qwen/qwen-2.5-72b-instruct",
        label="Qwen 2.5 72B Instruct",
        provider_family="Qwen",
        prompt_cost_per_1m_usd=0.12,
        completion_cost_per_1m_usd=0.39,
        context_window=32768,
    ),
)

_PRICING_BY_MODEL: dict[str, OpenRouterModelCatalogEntry] = {
    entry.model.lower(): entry for entry in OPENROUTER_MODEL_CATALOG
}


def lookup_openrouter_pricing(model: str) -> tuple[float, float] | None:
    """Return (prompt_per_1m_usd, completion_per_1m_usd) for known OpenRouter models."""
    normalized = model.strip().lower()
    if not normalized:
        return None
    if normalized.endswith(":free"):
        return (0.0, 0.0)
    direct = _PRICING_BY_MODEL.get(normalized)
    if direct is not None:
        return (direct.prompt_cost_per_1m_usd, direct.completion_cost_per_1m_usd)
    base_name = normalized.split(":", maxsplit=1)[0]
    base_entry = _PRICING_BY_MODEL.get(base_name)
    if base_entry is not None:
        return (base_entry.prompt_cost_per_1m_usd, base_entry.completion_cost_per_1m_usd)
    return None


def estimate_query_cost_usd(
    model: str,
    *,
    prompt_tokens: float,
    completion_tokens: float,
) -> float | None:
    """Estimate USD cost for a query from token counts and OpenRouter catalog pricing."""
    pricing = lookup_openrouter_pricing(model)
    if pricing is None:
        return None
    prompt_rate, completion_rate = pricing
    return (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000.0


def _resolve_accuracy(
    metrics: dict[str, float],
    completion_rate: float,
) -> tuple[float | None, str]:
    """Derive primary accuracy score in [0, 1] and provenance label from run metrics."""
    if "avg_judge_score" in metrics:
        return round(metrics["avg_judge_score"], 4), "judge_overall"

    judge_parts = [
        metrics[key]
        for key in ("avg_faithfulness", "avg_answer_relevance", "avg_context_recall")
        if key in metrics
    ]
    if judge_parts:
        return round(_mean(judge_parts), 4), "judge_partial"

    if "mrr" in metrics:
        return round(metrics["mrr"], 4), "retrieval_mrr"

    if "recall_at_k" in metrics:
        return round(metrics["recall_at_k"], 4), "retrieval_recall_at_k"

    return round(completion_rate, 4), "completion_rate"


def _aggregate_metrics_without_cases(runs: Sequence[EvalRunRecord]) -> dict[str, float]:
    """Aggregate run-level metrics dictionaries when raw case_results are absent."""
    keys: set[str] = set()
    for run in runs:
        keys.update(run.metrics.keys())

    sum_keys = {
        "total_cases",
        "completed_cases",
        "failed_cases",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_tokens",
        "total_cost_usd",
        "total_judge_tokens",
        "total_judge_cost_usd",
    }

    aggregated: dict[str, float] = {}
    for key in sorted(keys):
        vals = [run.metrics[key] for run in runs if key in run.metrics]
        if not vals:
            continue
        if key in sum_keys:
            aggregated[key] = round(sum(vals), 6)
        elif key == "p95_latency_ms":
            aggregated[key] = round(max(vals), 2)
        else:
            aggregated[key] = round(_mean(vals), 4)
    return aggregated


def _build_model_row(
    model: str,
    model_runs: Sequence[EvalRunRecord],
    *,
    aggregation: ComparisonAggregation,
) -> ModelComparisonRow:
    ordered_desc = sorted(
        model_runs,
        key=lambda r: (r.created_at, r.completed_at or r.created_at),
        reverse=True,
    )
    selected_runs = (
        [ordered_desc[0]] if aggregation == ComparisonAggregation.LATEST else ordered_desc
    )
    latest_run = ordered_desc[0]

    combined_cases = [case for run in selected_runs for case in run.case_results]
    if combined_cases:
        metrics = compute_run_metrics(combined_cases)
        completed = [c for c in combined_cases if c.status == EvalCaseStatus.COMPLETED]
        total_cases = len(combined_cases)
        completed_cases = len(completed)
        failed_cases = total_cases - completed_cases
        avg_prompt_tokens = round(_mean([float(c.prompt_tokens) for c in completed]), 2)
        avg_completion_tokens = round(_mean([float(c.completion_tokens) for c in completed]), 2)
        if completed:
            latencies = [c.latency_ms for c in completed]
            metrics["avg_latency_ms"] = round(_mean(latencies), 2)
            metrics["p95_latency_ms"] = round(_percentile(latencies, 0.95), 2)
    else:
        metrics = _aggregate_metrics_without_cases(selected_runs)
        total_cases = int(
            metrics.get("total_cases") or sum(run.total_cases for run in selected_runs)
        )
        completed_cases = int(
            metrics.get("completed_cases") or sum(run.completed_cases for run in selected_runs)
        )
        failed_cases = int(
            metrics.get("failed_cases") or sum(run.failed_cases for run in selected_runs)
        )
        if completed_cases > 0:
            avg_prompt_tokens = round(
                metrics.get("total_prompt_tokens", 0.0) / completed_cases, 2
            )
            avg_completion_tokens = round(
                metrics.get("total_completion_tokens", 0.0) / completed_cases, 2
            )
        else:
            avg_prompt_tokens = 0.0
            avg_completion_tokens = 0.0

    completion_rate = (
        round(metrics["completion_rate"], 4)
        if "completion_rate" in metrics
        else (round(completed_cases / total_cases, 4) if total_cases > 0 else 0.0)
    )
    accuracy_score, accuracy_source = _resolve_accuracy(metrics, completion_rate)
    accuracy_pct = round(accuracy_score * 100.0, 2) if accuracy_score is not None else None

    total_cost_usd: float | None = None
    avg_cost_per_query_usd: float | None = None
    cost_per_1k_queries_usd: float | None = None
    cost_source = CostSource.UNAVAILABLE

    if "total_cost_usd" in metrics and completed_cases > 0:
        total_cost_usd = round(metrics["total_cost_usd"], 6)
        avg_cost = total_cost_usd / completed_cases
        avg_cost_per_query_usd = round(avg_cost, 6)
        cost_per_1k_queries_usd = round(avg_cost * 1000.0, 4)
        cost_source = CostSource.MEASURED
    elif completed_cases > 0 and (avg_prompt_tokens > 0 or avg_completion_tokens > 0):
        est_per_query = estimate_query_cost_usd(
            model,
            prompt_tokens=avg_prompt_tokens,
            completion_tokens=avg_completion_tokens,
        )
        if est_per_query is not None:
            avg_cost_per_query_usd = round(est_per_query, 6)
            total_cost_usd = round(est_per_query * completed_cases, 6)
            cost_per_1k_queries_usd = round(est_per_query * 1000.0, 4)
            cost_source = CostSource.ESTIMATED

    dataset_ids = {r.dataset_id for r in selected_runs if r.dataset_id}
    corpus_ids = {r.corpus_id for r in selected_runs if r.corpus_id}

    return ModelComparisonRow(
        model=model,
        provider=latest_run.provider,
        run_count=len(selected_runs),
        run_ids=[r.id for r in selected_runs],
        latest_run_id=latest_run.id,
        latest_run_name=latest_run.name,
        latest_run_at=latest_run.completed_at or latest_run.created_at,
        dataset_id=next(iter(dataset_ids)) if len(dataset_ids) == 1 else latest_run.dataset_id,
        corpus_id=next(iter(corpus_ids)) if len(corpus_ids) == 1 else latest_run.corpus_id,
        total_cases=total_cases,
        completed_cases=completed_cases,
        failed_cases=failed_cases,
        completion_rate=completion_rate,
        accuracy_score=accuracy_score,
        accuracy_pct=accuracy_pct,
        accuracy_source=accuracy_source,
        avg_faithfulness=metrics.get("avg_faithfulness"),
        avg_answer_relevance=metrics.get("avg_answer_relevance"),
        avg_context_recall=metrics.get("avg_context_recall"),
        mrr=metrics.get("mrr"),
        recall_at_k=metrics.get("recall_at_k"),
        citation_coverage_rate=metrics.get("citation_coverage_rate"),
        invalid_citation_rate=metrics.get("invalid_citation_rate"),
        avg_latency_ms=round(metrics.get("avg_latency_ms", 0.0), 2),
        p95_latency_ms=round(metrics.get("p95_latency_ms", 0.0), 2),
        avg_ttft_ms=metrics.get("avg_ttft_ms"),
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
        avg_tokens_per_case=round(
            metrics.get("avg_tokens_per_case", avg_prompt_tokens + avg_completion_tokens), 2
        ),
        total_cost_usd=total_cost_usd,
        avg_cost_per_query_usd=avg_cost_per_query_usd,
        cost_per_1k_queries_usd=cost_per_1k_queries_usd,
        cost_source=cost_source,
    )


def _dominates(candidate: ModelComparisonRow, target: ModelComparisonRow) -> bool:
    """Return True if candidate is >= target on accuracy and <= on latency & cost."""
    cand_acc = candidate.accuracy_score if candidate.accuracy_score is not None else 0.0
    targ_acc = target.accuracy_score if target.accuracy_score is not None else 0.0
    if cand_acc + _PARETO_EPS < targ_acc:
        return False
    if candidate.p95_latency_ms - _PARETO_EPS > target.p95_latency_ms:
        return False

    strictly_better = (cand_acc > targ_acc + _PARETO_EPS) or (
        candidate.p95_latency_ms < target.p95_latency_ms - _PARETO_EPS
    )

    if target.cost_per_1k_queries_usd is not None:
        if candidate.cost_per_1k_queries_usd is None:
            return False
        if candidate.cost_per_1k_queries_usd - _PARETO_EPS > target.cost_per_1k_queries_usd:
            return False
        if candidate.cost_per_1k_queries_usd < target.cost_per_1k_queries_usd - _PARETO_EPS:
            strictly_better = True

    return strictly_better


def _compute_value_scores(rows: list[ModelComparisonRow]) -> None:
    """Populate normalized 0..100 composite value_score balancing accuracy, speed, and cost."""
    if not rows:
        return
    latencies = [r.p95_latency_ms for r in rows]
    min_lat, max_lat = min(latencies), max(latencies)
    lat_span = max_lat - min_lat

    costs = [r.cost_per_1k_queries_usd for r in rows if r.cost_per_1k_queries_usd is not None]
    min_cost = min(costs) if costs else 0.0
    max_cost = max(costs) if costs else 0.0
    cost_span = max_cost - min_cost

    for row in rows:
        acc_norm = row.accuracy_score if row.accuracy_score is not None else 0.0
        speed_norm = (
            1.0 - ((row.p95_latency_ms - min_lat) / lat_span) if lat_span > _PARETO_EPS else 1.0
        )
        if row.cost_per_1k_queries_usd is not None:
            cost_norm = (
                1.0 - ((row.cost_per_1k_queries_usd - min_cost) / cost_span)
                if cost_span > _PARETO_EPS
                else 1.0
            )
            composite = (0.60 * acc_norm) + (0.20 * speed_norm) + (0.20 * cost_norm)
        else:
            composite = (0.75 * acc_norm) + (0.25 * speed_norm)
        row.value_score = round(composite * 100.0, 2)


def _annotate_winners_and_pareto(rows: list[ModelComparisonRow]) -> ModelComparisonSummary:
    """Mark Pareto-optimal rows, winner badges, and compute cross-model summary."""
    if not rows:
        return ModelComparisonSummary()

    _compute_value_scores(rows)

    for idx, row in enumerate(rows):
        dominated = any(
            idx != other_idx and _dominates(other, row)
            for other_idx, other in enumerate(rows)
        )
        row.is_pareto_optimal = not dominated

    best_accuracy_row = max(
        rows,
        key=lambda r: (
            r.accuracy_score if r.accuracy_score is not None else -1.0,
            -r.p95_latency_ms,
        ),
    )
    fastest_p95_row = min(
        rows,
        key=lambda r: (
            r.p95_latency_ms,
            -(r.accuracy_score if r.accuracy_score is not None else 0.0),
        ),
    )
    costed_rows = [r for r in rows if r.cost_per_1k_queries_usd is not None]
    lowest_cost_row = (
        min(
            costed_rows,
            key=lambda r: (
                r.cost_per_1k_queries_usd
                if r.cost_per_1k_queries_usd is not None
                else float("inf"),
                -(r.accuracy_score if r.accuracy_score is not None else 0.0),
            ),
        )
        if costed_rows
        else None
    )
    best_value_row = max(
        rows,
        key=lambda r: (
            r.value_score if r.value_score is not None else -1.0,
            r.accuracy_score if r.accuracy_score is not None else -1.0,
        ),
    )

    for row in rows:
        badges: list[str] = []
        if row.model == best_accuracy_row.model:
            badges.append("Top Accuracy")
        if row.model == fastest_p95_row.model:
            badges.append("Fastest p95")
        if lowest_cost_row is not None and row.model == lowest_cost_row.model:
            badges.append("Lowest Cost")
        if row.model == best_value_row.model and len(rows) > 1:
            badges.append("Best Value")
        if row.is_pareto_optimal:
            badges.append("Pareto Optimal")
        row.badges = badges

    return ModelComparisonSummary(
        total_models=len(rows),
        total_runs_analyzed=sum(r.run_count for r in rows),
        best_accuracy_model=best_accuracy_row.model,
        fastest_p95_model=fastest_p95_row.model,
        lowest_cost_model=lowest_cost_row.model if lowest_cost_row is not None else None,
        best_value_model=best_value_row.model,
        pareto_optimal_models=[r.model for r in rows if r.is_pareto_optimal],
    )


def _sort_rows(
    rows: list[ModelComparisonRow],
    sort_by: ComparisonSortBy,
) -> list[ModelComparisonRow]:
    if sort_by == ComparisonSortBy.P95_LATENCY:
        return sorted(
            rows,
            key=lambda r: (
                r.p95_latency_ms,
                -(r.accuracy_score if r.accuracy_score is not None else -1.0),
                r.model,
            ),
        )
    if sort_by == ComparisonSortBy.COST_PER_1K:
        return sorted(
            rows,
            key=lambda r: (
                r.cost_per_1k_queries_usd is None,
                r.cost_per_1k_queries_usd
                if r.cost_per_1k_queries_usd is not None
                else float("inf"),
                -(r.accuracy_score if r.accuracy_score is not None else -1.0),
                r.model,
            ),
        )
    if sort_by == ComparisonSortBy.VALUE:
        return sorted(
            rows,
            key=lambda r: (
                -(r.value_score if r.value_score is not None else -1.0),
                -(r.accuracy_score if r.accuracy_score is not None else -1.0),
                r.p95_latency_ms,
                r.model,
            ),
        )
    return sorted(
        rows,
        key=lambda r: (
            -(r.accuracy_score if r.accuracy_score is not None else -1.0),
            r.p95_latency_ms,
            r.cost_per_1k_queries_usd if r.cost_per_1k_queries_usd is not None else float("inf"),
            r.model,
        ),
    )


def build_model_comparison_matrix(
    runs: Sequence[EvalRunRecord],
    *,
    dataset_id: str | None = None,
    corpus_id: str | None = None,
    models: Sequence[str] | None = None,
    run_ids: Sequence[str] | None = None,
    aggregation: ComparisonAggregation = ComparisonAggregation.LATEST,
    sort_by: ComparisonSortBy = ComparisonSortBy.ACCURACY,
) -> ModelComparisonMatrixResponse:
    """Aggregate scoped eval runs into a side-by-side OpenRouter model comparison matrix."""
    model_filter = {m.strip() for m in models if m.strip()} if models else None
    run_id_filter = {rid.strip() for rid in run_ids if rid.strip()} if run_ids else None

    eligible: list[EvalRunRecord] = []
    for run in runs:
        if dataset_id is not None and run.dataset_id != dataset_id:
            continue
        if corpus_id is not None and run.corpus_id != corpus_id:
            continue
        if model_filter is not None and run.model not in model_filter:
            continue
        if run_id_filter is not None:
            if run.id not in run_id_filter:
                continue
        elif run.status != EvalRunStatus.COMPLETED:
            continue
        if run.status in {EvalRunStatus.QUEUED, EvalRunStatus.RUNNING}:
            continue
        eligible.append(run)

    grouped: dict[str, list[EvalRunRecord]] = defaultdict(list)
    for run in eligible:
        grouped[run.model].append(run)

    rows = [
        _build_model_row(model_name, model_runs, aggregation=aggregation)
        for model_name, model_runs in grouped.items()
    ]
    summary = _annotate_winners_and_pareto(rows)
    sorted_rows = _sort_rows(rows, sort_by)
    # Keep pareto_optimal_models ordered consistently with displayed rows
    summary.pareto_optimal_models = [r.model for r in sorted_rows if r.is_pareto_optimal]

    return ModelComparisonMatrixResponse(
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        aggregation=aggregation,
        sort_by=sort_by,
        models=sorted_rows,
        summary=summary,
        catalog_models=list(OPENROUTER_MODEL_CATALOG),
    )
