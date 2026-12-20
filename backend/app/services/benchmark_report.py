"""Exportable Markdown and JSON benchmark report generators for EvalLens."""

import re
from collections.abc import Sequence
from datetime import UTC, datetime

from app.models.eval_run import (
    BenchmarkReportFormat,
    BenchmarkReportRunSummary,
    ComparisonAggregation,
    ComparisonSortBy,
    EvalCaseDiffStatus,
    EvalRunDiffReportPayload,
    EvalRunDiffResponse,
    EvalRunRecord,
    EvalRunReportPayload,
    ModelComparisonMatrixResponse,
    ModelComparisonReportPayload,
)
from app.services.model_comparison import build_model_comparison_matrix
from app.services.run_diff import build_eval_run_diff

_METRIC_LABELS: dict[str, str] = {
    "judge_overall": "Judge Overall",
    "avg_judge_score": "Avg Judge Score",
    "faithfulness": "Faithfulness",
    "avg_faithfulness": "Avg Faithfulness",
    "answer_relevance": "Answer Relevance",
    "avg_answer_relevance": "Avg Answer Relevance",
    "context_recall": "Context Recall",
    "avg_context_recall": "Avg Context Recall",
    "mrr": "MRR",
    "recall_at_k": "Recall@K",
    "recall_at_1": "Recall@1",
    "recall_at_3": "Recall@3",
    "recall_at_5": "Recall@5",
    "recall_at_10": "Recall@10",
    "hit_at_k": "Hit@K",
    "precision_at_k": "Precision@K",
    "completion_rate": "Completion Rate",
    "citation_coverage_rate": "Citation Coverage",
    "invalid_citation_rate": "Invalid Citation Rate",
    "avg_latency_ms": "Avg Latency",
    "p95_latency_ms": "p95 Latency",
    "avg_ttft_ms": "Avg TTFT",
    "total_cost_usd": "Total Cost (USD)",
    "total_tokens": "Total Tokens",
    "avg_tokens_per_case": "Avg Tokens / Case",
}

_COUNT_METRIC_KEYS = {
    "total_cases",
    "completed_cases",
    "failed_cases",
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_tokens",
    "total_judge_tokens",
}


def _slugify(raw: str, *, fallback: str = "report") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip().lower()).strip("-.")
    return cleaned[:64] if cleaned else fallback


def build_report_filename(
    prefix: str,
    fmt: BenchmarkReportFormat,
    *,
    identifier: str | None = None,
) -> str:
    """Build a safe download filename for an exported Markdown or JSON benchmark report."""
    ext = "md" if fmt == BenchmarkReportFormat.MARKDOWN else "json"
    base = _slugify(prefix, fallback="evallens-report")
    if identifier:
        ident = _slugify(identifier, fallback="")
        if ident:
            return f"{base}-{ident}.{ext}"
    return f"{base}.{ext}"


def _media_type_for(fmt: BenchmarkReportFormat) -> str:
    if fmt == BenchmarkReportFormat.MARKDOWN:
        return "text/markdown; charset=utf-8"
    return "application/json; charset=utf-8"


def _md_cell(value: object) -> str:
    text = str(value)
    text = text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
    return " ".join(text.split())


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    header_line = "| " + " | ".join(_md_cell(h) for h in headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_md_cell(cell) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *body_lines])


def _fmt_pct(value: float | None, *, is_pct: bool = False) -> str:
    if value is None:
        return "—"
    pct = value if is_pct else value * 100.0
    return f"{pct:.1f}%"


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 1000.0:
        return f"{value / 1000.0:.2f} s"
    return f"{round(value)} ms"


def _fmt_usd(value: float | None, *, per_1k: bool = False) -> str:
    if value is None:
        return "—"
    if value == 0.0:
        return "$0.00"
    if per_1k:
        return f"${value:.4f}" if value < 0.01 else f"${value:.2f}"
    return f"${value:.4f}" if value < 0.01 else f"${value:.3f}"


def _fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_metric_label(key: str) -> str:
    return _METRIC_LABELS.get(key, key.replace("_", " ").title())


def _fmt_metric_value(key: str, value: float | None) -> str:
    if value is None:
        return "—"
    if key.endswith("_ms"):
        return _fmt_ms(value)
    if "cost_usd" in key:
        return _fmt_usd(value)
    if key in _COUNT_METRIC_KEYS:
        return str(int(round(value)))
    if key == "avg_tokens_per_case":
        return f"{value:.1f}"
    if key == "mrr":
        return f"{value:.3f}"
    return f"{value * 100.0:.1f}%"


def _fmt_metric_delta(key: str, delta: float | None) -> str:
    if delta is None:
        return "—"
    sign = "+" if delta > 0 else ""
    if key.endswith("_ms"):
        if abs(delta) >= 1000.0:
            return f"{sign}{delta / 1000.0:.2f} s"
        return f"{sign}{round(delta)} ms"
    if "cost_usd" in key:
        return f"{sign}${delta:.4f}"
    if key in _COUNT_METRIC_KEYS:
        return f"{sign}{int(round(delta))}"
    if key == "avg_tokens_per_case":
        return f"{sign}{delta:.1f}"
    if key == "mrr":
        return f"{sign}{delta:.3f}"
    return f"{sign}{delta * 100.0:.1f} pp"


def _to_run_summary(run: EvalRunRecord) -> BenchmarkReportRunSummary:
    return BenchmarkReportRunSummary(
        run_id=run.id,
        name=run.name,
        model=run.model,
        provider=run.provider,
        corpus_id=run.corpus_id,
        dataset_id=run.dataset_id,
        status=run.status,
        total_cases=run.total_cases,
        completed_cases=run.completed_cases,
        failed_cases=run.failed_cases,
        metrics=dict(run.metrics),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


def _truncate_text(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def build_comparison_report_payload(
    runs: Sequence[EvalRunRecord],
    *,
    dataset_id: str | None = None,
    corpus_id: str | None = None,
    models: Sequence[str] | None = None,
    run_ids: Sequence[str] | None = None,
    aggregation: ComparisonAggregation = ComparisonAggregation.LATEST,
    sort_by: ComparisonSortBy = ComparisonSortBy.ACCURACY,
    title: str | None = None,
    include_cases: bool = False,
    generated_at: datetime | None = None,
) -> ModelComparisonReportPayload:
    """Build a structured model comparison benchmark report payload."""
    matrix: ModelComparisonMatrixResponse = build_model_comparison_matrix(
        runs,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        models=models,
        run_ids=run_ids,
        aggregation=aggregation,
        sort_by=sort_by,
    )
    included_run_ids = [rid for row in matrix.models for rid in row.run_ids]
    run_by_id = {run.id: run for run in runs}
    included_runs = [run_by_id[rid] for rid in included_run_ids if rid in run_by_id]

    cases_by_run = (
        {run.id: list(run.case_results) for run in included_runs}
        if include_cases
        else None
    )

    cleaned_title = title.strip() if title and title.strip() else "EvalLens Model Benchmark Report"
    return ModelComparisonReportPayload(
        title=cleaned_title,
        generated_at=generated_at or datetime.now(UTC),
        dataset_id=matrix.dataset_id,
        corpus_id=matrix.corpus_id,
        aggregation=matrix.aggregation,
        sort_by=matrix.sort_by,
        summary=matrix.summary,
        models=matrix.models,
        runs=[_to_run_summary(r) for r in included_runs],
        cases_by_run=cases_by_run,
    )


def render_comparison_markdown(payload: ModelComparisonReportPayload) -> str:
    """Render a model comparison benchmark report as GitHub-flavored Markdown."""
    lines: list[str] = [
        f"# {payload.title}",
        "",
        f"- **Generated:** {payload.generated_at.isoformat()}",
        f"- **Dataset:** {payload.dataset_id or 'All datasets'}",
        f"- **Corpus:** {payload.corpus_id or 'All corpora'}",
        f"- **Aggregation:** `{payload.aggregation.value}`",
        f"- **Sort By:** `{payload.sort_by.value}`",
        f"- **Models Compared:** {payload.summary.total_models}",
        f"- **Runs Analyzed:** {payload.summary.total_runs_analyzed}",
        "",
    ]

    if not payload.models:
        lines.extend(
            [
                "## Model Comparison Matrix",
                "",
                "_No completed evaluation runs matched the selected filters._",
                "",
            ]
        )
        return "\n".join(lines)

    pareto_list = (
        ", ".join(f"`{m}`" for m in payload.summary.pareto_optimal_models)
        if payload.summary.pareto_optimal_models
        else "None"
    )
    lines.extend(
        [
            "## Summary & Pareto Winners",
            "",
            f"- **Top Accuracy:** `{payload.summary.best_accuracy_model or '—'}`",
            f"- **Fastest p95 Latency:** `{payload.summary.fastest_p95_model or '—'}`",
            f"- **Lowest Cost / 1k Queries:** `{payload.summary.lowest_cost_model or '—'}`",
            f"- **Best Overall Value:** `{payload.summary.best_value_model or '—'}`",
            f"- **Pareto-Optimal Frontier:** {pareto_list}",
            "",
            "## Model Comparison Matrix",
            "",
        ]
    )

    matrix_headers = [
        "Model",
        "Accuracy",
        "Faithfulness",
        "Relevance",
        "Context Recall",
        "MRR",
        "Recall@K",
        "Citations",
        "p95 Latency",
        "Avg Latency",
        "Cost / 1k Queries",
        "Cost Source",
        "Value Score",
        "Badges",
    ]
    matrix_rows: list[list[object]] = []
    for row in payload.models:
        matrix_rows.append(
            [
                row.model,
                _fmt_pct(row.accuracy_pct, is_pct=True),
                _fmt_pct(row.avg_faithfulness),
                _fmt_pct(row.avg_answer_relevance),
                _fmt_pct(row.avg_context_recall),
                _fmt_float(row.mrr),
                _fmt_pct(row.recall_at_k),
                _fmt_pct(row.citation_coverage_rate),
                _fmt_ms(row.p95_latency_ms),
                _fmt_ms(row.avg_latency_ms),
                _fmt_usd(row.cost_per_1k_queries_usd, per_1k=True),
                row.cost_source.value,
                f"{row.value_score:.1f}" if row.value_score is not None else "—",
                ", ".join(row.badges) if row.badges else "—",
            ]
        )
    lines.append(_md_table(matrix_headers, matrix_rows))
    lines.append("")

    if payload.runs:
        lines.extend(["## Included Evaluation Runs", ""])
        run_headers = [
            "Run ID",
            "Name",
            "Model",
            "Status",
            "Cases",
            "Avg Judge",
            "p95 Latency",
            "Created At",
        ]
        run_rows: list[list[object]] = []
        for run in payload.runs:
            run_rows.append(
                [
                    run.run_id,
                    run.name,
                    run.model,
                    run.status.value,
                    f"{run.completed_cases}/{run.total_cases}",
                    _fmt_metric_value("avg_judge_score", run.metrics.get("avg_judge_score")),
                    _fmt_metric_value("p95_latency_ms", run.metrics.get("p95_latency_ms")),
                    run.created_at.isoformat(),
                ]
            )
        lines.append(_md_table(run_headers, run_rows))
        lines.append("")

    if payload.cases_by_run:
        lines.extend(["## Per-Case Breakdown", ""])
        for run in payload.runs:
            cases = payload.cases_by_run.get(run.run_id, [])
            if not cases:
                continue
            lines.append(f"### {run.model} (`{run.run_id}`)")
            lines.append("")
            case_headers = [
                "Case ID",
                "Status",
                "Question",
                "Judge Overall",
                "MRR",
                "Recall@K",
                "Latency",
                "Tokens",
                "Cost",
            ]
            case_rows: list[list[object]] = [
                [
                    case.case_id,
                    case.status.value,
                    _truncate_text(case.question, 90),
                    _fmt_pct(case.scores.get("judge_overall")),
                    _fmt_float(case.scores.get("mrr")),
                    _fmt_pct(case.scores.get("recall_at_k")),
                    _fmt_ms(case.latency_ms),
                    case.total_tokens,
                    _fmt_usd(case.cost_usd),
                ]
                for case in cases
            ]
            lines.append(_md_table(case_headers, case_rows))
            lines.append("")

    return "\n".join(lines)


def export_comparison_report(
    runs: Sequence[EvalRunRecord],
    *,
    fmt: BenchmarkReportFormat = BenchmarkReportFormat.MARKDOWN,
    dataset_id: str | None = None,
    corpus_id: str | None = None,
    models: Sequence[str] | None = None,
    run_ids: Sequence[str] | None = None,
    aggregation: ComparisonAggregation = ComparisonAggregation.LATEST,
    sort_by: ComparisonSortBy = ComparisonSortBy.ACCURACY,
    title: str | None = None,
    include_cases: bool = False,
) -> tuple[str, str, str]:
    """Generate a comparison benchmark report as (content, media_type, filename)."""
    payload = build_comparison_report_payload(
        runs,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        models=models,
        run_ids=run_ids,
        aggregation=aggregation,
        sort_by=sort_by,
        title=title,
        include_cases=include_cases,
    )
    content = (
        render_comparison_markdown(payload)
        if fmt == BenchmarkReportFormat.MARKDOWN
        else payload.model_dump_json(indent=2)
    )
    filename = build_report_filename(
        "evallens-model-comparison-report",
        fmt,
        identifier=dataset_id,
    )
    return content, _media_type_for(fmt), filename


def build_eval_run_report_payload(
    run: EvalRunRecord,
    *,
    title: str | None = None,
    include_cases: bool = True,
    generated_at: datetime | None = None,
) -> EvalRunReportPayload:
    """Build a structured JSON benchmark report payload for a single eval run."""
    cleaned_title = (
        title.strip()
        if title and title.strip()
        else f"EvalLens Run Report: {run.name}"
    )
    return EvalRunReportPayload(
        title=cleaned_title,
        generated_at=generated_at or datetime.now(UTC),
        run=_to_run_summary(run),
        config=run.config,
        metrics=dict(run.metrics),
        case_results=list(run.case_results) if include_cases else [],
    )


def render_eval_run_markdown(payload: EvalRunReportPayload) -> str:
    """Render a single evaluation run benchmark report as Markdown."""
    run = payload.run
    cfg = payload.config
    lines: list[str] = [
        f"# {payload.title}",
        "",
        f"- **Generated:** {payload.generated_at.isoformat()}",
        f"- **Run ID:** `{run.run_id}`",
        f"- **Model:** `{run.model}` ({run.provider or 'openrouter'})",
        f"- **Status:** `{run.status.value}`",
        f"- **Dataset:** `{run.dataset_id or '—'}`",
        f"- **Corpus:** `{run.corpus_id}`",
        (
            f"- **Cases:** {run.completed_cases}/{run.total_cases} completed "
            f"({run.failed_cases} failed)"
        ),
        (
            f"- **Config:** `top_k={cfg.top_k}`, `rerank={cfg.rerank}`, "
            f"`judge_enabled={cfg.judge_enabled}`"
            + (f", `judge_model={cfg.judge_model}`" if cfg.judge_model else "")
        ),
        f"- **Created:** {run.created_at.isoformat()}",
        "",
    ]

    if payload.metrics:
        lines.extend(["## Aggregate Metrics", ""])
        metric_rows: list[list[object]] = [
            [_fmt_metric_label(key), _fmt_metric_value(key, val)]
            for key, val in sorted(payload.metrics.items())
        ]
        lines.append(_md_table(["Metric", "Value"], metric_rows))
        lines.append("")

    if payload.case_results:
        lines.extend(["## Case Results", ""])
        headers = [
            "Case ID",
            "Status",
            "Question",
            "Judge Overall",
            "Faithfulness",
            "Relevance",
            "Context Recall",
            "MRR",
            "Recall@K",
            "Citations",
            "Latency",
            "Tokens",
            "Cost",
        ]
        rows: list[list[object]] = [
            [
                case.case_id,
                case.status.value,
                _truncate_text(case.question, 90),
                _fmt_pct(case.scores.get("judge_overall")),
                _fmt_pct(case.scores.get("faithfulness")),
                _fmt_pct(case.scores.get("answer_relevance")),
                _fmt_pct(case.scores.get("context_recall")),
                _fmt_float(case.scores.get("mrr")),
                _fmt_pct(case.scores.get("recall_at_k")),
                ", ".join(f"[{idx}]" for idx in case.cited_indices) if case.cited_indices else "—",
                _fmt_ms(case.latency_ms),
                case.total_tokens,
                _fmt_usd(case.cost_usd),
            ]
            for case in payload.case_results
        ]
        lines.append(_md_table(headers, rows))
        lines.append("")

    return "\n".join(lines)


def export_eval_run_report(
    run: EvalRunRecord,
    *,
    fmt: BenchmarkReportFormat = BenchmarkReportFormat.MARKDOWN,
    title: str | None = None,
    include_cases: bool = True,
) -> tuple[str, str, str]:
    """Generate a single evaluation run benchmark report as (content, media_type, filename)."""
    payload = build_eval_run_report_payload(
        run,
        title=title,
        include_cases=include_cases,
    )
    content = (
        render_eval_run_markdown(payload)
        if fmt == BenchmarkReportFormat.MARKDOWN
        else payload.model_dump_json(indent=2)
    )
    filename = build_report_filename("evallens-run-report", fmt, identifier=run.id)
    return content, _media_type_for(fmt), filename


def build_run_diff_report_payload(
    base_run: EvalRunRecord,
    target_run: EvalRunRecord,
    *,
    primary_metric: str | None = None,
    change_filter: EvalCaseDiffStatus | None = None,
    title: str | None = None,
    generated_at: datetime | None = None,
) -> EvalRunDiffReportPayload:
    """Build a structured JSON benchmark report payload for a run-to-run diff."""
    diff: EvalRunDiffResponse = build_eval_run_diff(
        base_run,
        target_run,
        primary_metric=primary_metric,
        change_filter=change_filter,
    )
    cleaned_title = (
        title.strip()
        if title and title.strip()
        else f"EvalLens Run Diff Report: {base_run.name} → {target_run.name}"
    )
    return EvalRunDiffReportPayload(
        title=cleaned_title,
        generated_at=generated_at or datetime.now(UTC),
        change_filter=change_filter,
        diff=diff,
    )


def render_run_diff_markdown(payload: EvalRunDiffReportPayload) -> str:
    """Render a run-to-run regression diff report as GitHub-flavored Markdown."""
    diff = payload.diff
    counts = diff.counts
    lines: list[str] = [
        f"# {payload.title}",
        "",
        f"- **Generated:** {payload.generated_at.isoformat()}",
        (
            f"- **Base Run:** `{diff.base_run.run_id}` ({diff.base_run.name}, "
            f"`{diff.base_run.model}`, "
            f"{diff.base_run.completed_cases}/{diff.base_run.total_cases} cases)"
        ),
        (
            f"- **Target Run:** `{diff.target_run.run_id}` ({diff.target_run.name}, "
            f"`{diff.target_run.model}`, "
            f"{diff.target_run.completed_cases}/{diff.target_run.total_cases} cases)"
        ),
        f"- **Primary Metric:** `{diff.primary_metric or 'all'}`",
        f"- **Change Filter:** `{payload.change_filter.value if payload.change_filter else 'all'}`",
        (
            f"- **Case Summary:** {counts.total_cases} total · {counts.improved_cases} improved · "
            f"{counts.regressed_cases} regressed · {counts.mixed_cases} mixed · "
            f"{counts.unchanged_cases} unchanged · {counts.added_cases} added · "
            f"{counts.removed_cases} removed"
        ),
        "",
    ]

    all_metric_keys = sorted(
        set(diff.base_run.metrics.keys()) | set(diff.target_run.metrics.keys())
    )
    if all_metric_keys:
        lines.extend(["## Aggregate Metric Deltas", ""])
        metric_rows: list[list[object]] = []
        for key in all_metric_keys:
            base_val = diff.base_run.metrics.get(key)
            target_val = diff.target_run.metrics.get(key)
            delta = diff.metric_deltas.get(key)
            if key in diff.improved_metrics:
                direction = "Improved"
            elif key in diff.regressed_metrics:
                direction = "Regressed"
            else:
                direction = "Unchanged"
            metric_rows.append(
                [
                    _fmt_metric_label(key),
                    _fmt_metric_value(key, base_val),
                    _fmt_metric_value(key, target_val),
                    _fmt_metric_delta(key, delta),
                    direction,
                ]
            )
        lines.append(_md_table(["Metric", "Base", "Target", "Delta", "Status"], metric_rows))
        lines.append("")

    lines.extend(["## Case-Level Changes", ""])
    if not diff.cases:
        lines.append("_No test cases matched the active diff filter._")
        lines.append("")
        return "\n".join(lines)

    case_headers = [
        "Case ID",
        "Status",
        "Question",
        "Net Score Delta",
        "Improved Metrics",
        "Regressed Metrics",
        "Latency Delta",
        "Reason",
    ]
    case_rows: list[list[object]] = []
    for item in diff.cases:
        net_str = (
            f"{item.net_score_delta * 100.0:+.1f} pp"
            if item.net_score_delta is not None
            else "—"
        )
        lat_str = (
            _fmt_metric_delta("latency_ms", item.latency_delta_ms)
            if item.latency_delta_ms is not None
            else "—"
        )
        case_rows.append(
            [
                item.case_id,
                item.change_status.value,
                _truncate_text(item.question, 80),
                net_str,
                ", ".join(item.improved_metrics) if item.improved_metrics else "—",
                ", ".join(item.regressed_metrics) if item.regressed_metrics else "—",
                lat_str,
                item.change_reason or "—",
            ]
        )
    lines.append(_md_table(case_headers, case_rows))
    lines.append("")
    return "\n".join(lines)


def export_run_diff_report(
    base_run: EvalRunRecord,
    target_run: EvalRunRecord,
    *,
    fmt: BenchmarkReportFormat = BenchmarkReportFormat.MARKDOWN,
    primary_metric: str | None = None,
    change_filter: EvalCaseDiffStatus | None = None,
    title: str | None = None,
) -> tuple[str, str, str]:
    """Generate a run-to-run diff report as (content, media_type, filename)."""
    payload = build_run_diff_report_payload(
        base_run,
        target_run,
        primary_metric=primary_metric,
        change_filter=change_filter,
        title=title,
    )
    content = (
        render_run_diff_markdown(payload)
        if fmt == BenchmarkReportFormat.MARKDOWN
        else payload.model_dump_json(indent=2)
    )
    filename = build_report_filename(
        "evallens-run-diff-report",
        fmt,
        identifier=f"{base_run.id}-vs-{target_run.id}",
    )
    return content, _media_type_for(fmt), filename
