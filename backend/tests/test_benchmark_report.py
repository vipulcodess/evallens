"""Tests for exportable Markdown and JSON benchmark reports."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.models.eval_run import (
    BenchmarkReportFormat,
    EvalCaseDiffStatus,
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunRecord,
    EvalRunStatus,
)
from app.services.benchmark_report import (
    export_comparison_report,
    export_eval_run_report,
    export_run_diff_report,
)
from app.services.eval_runner import compute_run_metrics
from app.services.store import EvalRunStore
from tests.auth_helpers import auth_headers, create_authed_app


def _make_case(
    case_id: str,
    *,
    question: str = "How does RRF work?",
    latency_ms: float = 150.0,
    faithfulness: float = 0.9,
    answer_relevance: float = 0.9,
    context_recall: float = 0.85,
    mrr: float = 1.0,
    cost_usd: float | None = 0.001,
) -> EvalCaseResult:
    overall = round((faithfulness + answer_relevance + context_recall) / 3.0, 4)
    return EvalCaseResult(
        case_id=case_id,
        question=question,
        expected_answer="RRF sums reciprocal ranks.",
        generated_answer="RRF sums reciprocal ranks [1].",
        status=EvalCaseStatus.COMPLETED,
        cited_indices=[1],
        latency_ms=latency_ms,
        retrieval_latency_ms=10.0,
        generation_latency_ms=max(0.0, latency_ms - 10.0),
        prompt_tokens=200,
        completion_tokens=60,
        total_tokens=260,
        cost_usd=cost_usd,
        scores={
            "mrr": mrr,
            "recall_at_k": mrr,
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "context_recall": context_recall,
            "judge_overall": overall,
        },
    )


def _make_run(
    run_id: str,
    *,
    name: str,
    model: str,
    cases: list[EvalCaseResult],
    created_at: datetime,
    dataset_id: str = "ds_1",
    corpus_id: str = "corp_1",
) -> EvalRunRecord:
    return EvalRunRecord(
        id=run_id,
        name=name,
        corpus_id=corpus_id,
        dataset_id=dataset_id,
        model=model,
        provider="openrouter",
        status=EvalRunStatus.COMPLETED,
        scope_key="user:user_alice",
        created_by="user_alice",
        config=EvalRunConfig(top_k=5, rerank=True, judge_enabled=True),
        total_cases=len(cases),
        completed_cases=len(cases),
        failed_cases=0,
        metrics=compute_run_metrics(cases),
        case_results=cases,
        created_at=created_at,
        completed_at=created_at + timedelta(seconds=2),
    )


def test_export_comparison_report_markdown_and_json() -> None:
    """Comparison report renders GFM tables/winners in Markdown and structured JSON."""
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    sonnet_run = _make_run(
        "run_sonnet",
        name="Benchmark · Sonnet",
        model="anthropic/claude-3.5-sonnet",
        created_at=t0,
        cases=[
            _make_case(
                "c1",
                question="What is | pipe?\nLine two",
                latency_ms=850.0,
                faithfulness=0.96,
                answer_relevance=0.95,
                context_recall=0.94,
                cost_usd=0.003,
            )
        ],
    )
    flash_run = _make_run(
        "run_flash",
        name="Benchmark · Flash",
        model="google/gemini-2.5-flash",
        created_at=t0 + timedelta(minutes=1),
        cases=[
            _make_case(
                "c1",
                question="What is | pipe?\nLine two",
                latency_ms=180.0,
                faithfulness=0.88,
                answer_relevance=0.89,
                context_recall=0.87,
                cost_usd=0.0002,
            )
        ],
    )

    md_content, md_type, md_name = export_comparison_report(
        [sonnet_run, flash_run],
        fmt=BenchmarkReportFormat.MARKDOWN,
        dataset_id="ds_1",
        include_cases=True,
    )
    assert md_type == "text/markdown; charset=utf-8"
    assert md_name == "evallens-model-comparison-report-ds_1.md"
    assert "# EvalLens Model Benchmark Report" in md_content
    assert "## Summary & Pareto Winners" in md_content
    assert "## Model Comparison Matrix" in md_content
    assert "| anthropic/claude-3.5-sonnet |" in md_content
    assert "| google/gemini-2.5-flash |" in md_content
    assert "## Included Evaluation Runs" in md_content
    assert "## Per-Case Breakdown" in md_content
    # Pipe characters and newlines in case questions must be escaped/collapsed inside table rows
    assert "What is \\| pipe? Line two" in md_content

    json_content, json_type, json_name = export_comparison_report(
        [sonnet_run, flash_run],
        fmt=BenchmarkReportFormat.JSON,
        dataset_id="ds_1",
        include_cases=True,
    )
    assert json_type == "application/json; charset=utf-8"
    assert json_name == "evallens-model-comparison-report-ds_1.json"
    parsed = json.loads(json_content)
    assert parsed["schema_version"] == "1.0"
    assert parsed["report_type"] == "model_comparison"
    assert parsed["summary"]["best_accuracy_model"] == "anthropic/claude-3.5-sonnet"
    assert parsed["summary"]["fastest_p95_model"] == "google/gemini-2.5-flash"
    assert len(parsed["models"]) == 2
    assert len(parsed["runs"]) == 2
    assert "run_sonnet" in parsed["cases_by_run"]


def test_export_comparison_report_handles_empty_runs() -> None:
    """Empty comparison exports render a clean empty-state Markdown report and empty JSON."""
    md_content, _, _ = export_comparison_report([], fmt=BenchmarkReportFormat.MARKDOWN)
    assert "_No completed evaluation runs matched the selected filters._" in md_content

    json_content, _, _ = export_comparison_report([], fmt=BenchmarkReportFormat.JSON)
    parsed = json.loads(json_content)
    assert parsed["models"] == []
    assert parsed["runs"] == []


def test_export_single_run_and_diff_reports() -> None:
    """Single-run and run-diff exporters produce valid Markdown and JSON reports."""
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    base_run = _make_run(
        "run_base",
        name="Baseline v1",
        model="openai/gpt-4o-mini",
        created_at=t0,
        cases=[
            _make_case("c_reg", faithfulness=0.95, answer_relevance=0.9, context_recall=0.9),
            _make_case("c_imp", faithfulness=0.45, answer_relevance=0.5, context_recall=0.5),
        ],
    )
    target_run = _make_run(
        "run_target",
        name="Candidate v2",
        model="openai/gpt-4o-mini",
        created_at=t0 + timedelta(minutes=5),
        cases=[
            _make_case("c_reg", faithfulness=0.55, answer_relevance=0.6, context_recall=0.6),
            _make_case("c_imp", faithfulness=0.92, answer_relevance=0.92, context_recall=0.9),
        ],
    )

    run_md, _, run_md_name = export_eval_run_report(
        target_run,
        fmt=BenchmarkReportFormat.MARKDOWN,
    )
    assert run_md_name == "evallens-run-report-run_target.md"
    assert "# EvalLens Run Report: Candidate v2" in run_md
    assert "## Aggregate Metrics" in run_md
    assert "## Case Results" in run_md
    assert "| c_reg |" in run_md

    run_json, _, _ = export_eval_run_report(
        target_run,
        fmt=BenchmarkReportFormat.JSON,
        include_cases=False,
    )
    run_parsed = json.loads(run_json)
    assert run_parsed["report_type"] == "eval_run"
    assert run_parsed["run"]["run_id"] == "run_target"
    assert run_parsed["case_results"] == []

    diff_md, _, diff_md_name = export_run_diff_report(
        base_run,
        target_run,
        fmt=BenchmarkReportFormat.MARKDOWN,
        change_filter=EvalCaseDiffStatus.REGRESSED,
    )
    assert diff_md_name == "evallens-run-diff-report-run_base-vs-run_target.md"
    assert "# EvalLens Run Diff Report: Baseline v1 → Candidate v2" in diff_md
    assert "## Aggregate Metric Deltas" in diff_md
    assert "## Case-Level Changes" in diff_md
    assert "| c_reg | regressed |" in diff_md
    assert "| c_imp |" not in diff_md

    diff_json, _, _ = export_run_diff_report(
        base_run,
        target_run,
        fmt=BenchmarkReportFormat.JSON,
    )
    diff_parsed = json.loads(diff_json)
    assert diff_parsed["report_type"] == "run_diff"
    assert diff_parsed["diff"]["counts"]["regressed_cases"] == 1
    assert diff_parsed["diff"]["counts"]["improved_cases"] == 1


def test_benchmark_report_endpoints_and_tenant_isolation(tmp_path: Path) -> None:
    """Report endpoints return Markdown/JSON with Content-Disposition and tenant isolation."""
    app = create_authed_app(db_path=str(tmp_path / "reports.db"))
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")
    store: EvalRunStore = app.state.eval_run_store

    def _persist(name: str, model: str, cases: list[EvalCaseResult]) -> str:
        run = store.create(
            name=name,
            corpus_id="corp_1",
            dataset_id="ds_1",
            model=model,
            provider="openrouter",
            scope_key="user:user_alice",
            created_by="user_alice",
            config=EvalRunConfig(top_k=5),
            total_cases=len(cases),
        )
        store.mark_running(run.id, total_cases=len(cases), scope_key="user:user_alice")
        store.finalize_run(
            run.id,
            status=EvalRunStatus.COMPLETED,
            metrics=compute_run_metrics(cases),
            case_results=cases,
        )
        return run.id

    r1_id = _persist(
        "Run 1",
        "openai/gpt-4o-mini",
        [_make_case("c1", faithfulness=0.80, latency_ms=220.0)],
    )
    r2_id = _persist(
        "Run 2",
        "anthropic/claude-3.5-sonnet",
        [_make_case("c1", faithfulness=0.95, latency_ms=420.0)],
    )

    with TestClient(app) as client:
        # 1. Model comparison Markdown & JSON reports
        cmp_md = client.get(
            "/api/eval-runs/compare/report?dataset_id=ds_1&format=markdown&download=true",
            headers=alice_headers,
        )
        assert cmp_md.status_code == 200
        assert cmp_md.headers["content-type"].startswith("text/markdown")
        assert (
            'attachment; filename="evallens-model-comparison-report-ds_1.md"'
            in cmp_md.headers["content-disposition"]
        )
        assert "anthropic/claude-3.5-sonnet" in cmp_md.text
        assert "openai/gpt-4o-mini" in cmp_md.text

        cmp_json = client.get(
            "/api/eval-runs/compare/report?dataset_id=ds_1&format=json&include_cases=true",
            headers=alice_headers,
        )
        assert cmp_json.status_code == 200
        assert cmp_json.headers["content-type"].startswith("application/json")
        cmp_body = cmp_json.json()
        assert cmp_body["report_type"] == "model_comparison"
        assert len(cmp_body["models"]) == 2
        assert r1_id in cmp_body["cases_by_run"]

        # 2. Single-run report & cross-tenant isolation
        run_md = client.get(
            f"/api/eval-runs/{r1_id}/report?format=markdown&download=true",
            headers=alice_headers,
        )
        assert run_md.status_code == 200
        assert f'attachment; filename="evallens-run-report-{r1_id}.md"' in run_md.headers[
            "content-disposition"
        ]
        assert "# EvalLens Run Report: Run 1" in run_md.text

        run_json = client.get(
            f"/api/eval-runs/{r1_id}/report?format=json",
            headers=alice_headers,
        )
        assert run_json.status_code == 200
        assert run_json.json()["run"]["run_id"] == r1_id

        bob_run = client.get(f"/api/eval-runs/{r1_id}/report", headers=bob_headers)
        assert bob_run.status_code == 404

        # 3. Diff report & cross-tenant isolation
        diff_md = client.get(
            f"/api/eval-runs/diff/report?base_run_id={r1_id}&target_run_id={r2_id}&format=markdown",
            headers=alice_headers,
        )
        assert diff_md.status_code == 200
        assert "# EvalLens Run Diff Report: Run 1 → Run 2" in diff_md.text
        assert "| c1 | improved |" in diff_md.text

        diff_json = client.get(
            f"/api/eval-runs/diff/report?base_run_id={r1_id}&target_run_id={r2_id}&format=json",
            headers=alice_headers,
        )
        assert diff_json.status_code == 200
        assert diff_json.json()["diff"]["counts"]["improved_cases"] == 1

        bob_diff = client.get(
            f"/api/eval-runs/diff/report?base_run_id={r1_id}&target_run_id={r2_id}",
            headers=bob_headers,
        )
        assert bob_diff.status_code == 404
