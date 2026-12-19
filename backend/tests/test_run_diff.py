"""Tests for run-to-run evaluation diff service and API endpoint."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.models.eval_run import (
    EvalCaseDiffStatus,
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunRecord,
    EvalRunStatus,
)
from app.services.eval_runner import compute_run_metrics
from app.services.run_diff import build_eval_run_diff
from app.services.store import EvalRunStore
from tests.auth_helpers import auth_headers, create_authed_app


def _make_case(
    case_id: str,
    *,
    status: EvalCaseStatus = EvalCaseStatus.COMPLETED,
    mrr: float = 1.0,
    faithfulness: float = 0.8,
    answer_relevance: float = 0.8,
    latency_ms: float = 120.0,
    total_tokens: int = 120,
    cost_usd: float | None = 0.001,
    answer: str | None = None,
    error: str | None = None,
) -> EvalCaseResult:
    scores = (
        {
            "mrr": mrr,
            "recall_at_k": mrr,
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "judge_overall": round((faithfulness + answer_relevance) / 2.0, 4),
        }
        if status == EvalCaseStatus.COMPLETED
        else {}
    )
    return EvalCaseResult(
        case_id=case_id,
        question=f"Question {case_id}?",
        expected_answer=f"Expected answer for {case_id}.",
        generated_answer=answer
        if answer is not None
        else (f"Generated {case_id} [1]." if status == EvalCaseStatus.COMPLETED else ""),
        status=status,
        error=error,
        cited_indices=[1] if status == EvalCaseStatus.COMPLETED else [],
        retrieved_chunk_ids=["chunk_1"] if status == EvalCaseStatus.COMPLETED else [],
        latency_ms=latency_ms,
        retrieval_latency_ms=10.0,
        generation_latency_ms=max(0.0, latency_ms - 10.0),
        prompt_tokens=80,
        completion_tokens=max(0, total_tokens - 80),
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        scores=scores,
    )


def _make_run(
    run_id: str,
    *,
    name: str,
    model: str,
    cases: list[EvalCaseResult],
    created_at: datetime,
) -> EvalRunRecord:
    return EvalRunRecord(
        id=run_id,
        name=name,
        corpus_id="corp_1",
        dataset_id="ds_1",
        model=model,
        provider="openrouter",
        status=EvalRunStatus.COMPLETED,
        scope_key="user:user_alice",
        created_by="user_alice",
        config=EvalRunConfig(top_k=5),
        total_cases=len(cases),
        completed_cases=sum(1 for c in cases if c.status == EvalCaseStatus.COMPLETED),
        failed_cases=sum(1 for c in cases if c.status == EvalCaseStatus.FAILED),
        metrics=compute_run_metrics(cases),
        case_results=cases,
        created_at=created_at,
        completed_at=created_at + timedelta(seconds=2),
    )


def test_build_eval_run_diff_classifies_and_sorts_all_change_types() -> None:
    """Service classifies improved, regressed, mixed, unchanged, added, and removed cases."""
    t0 = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
    base_run = _make_run(
        "run_base",
        name="Baseline Prompt v1",
        model="openai/gpt-4o-mini",
        created_at=t0,
        cases=[
            _make_case("c_reg_mild", faithfulness=0.9, answer_relevance=0.9, latency_ms=100.0),
            _make_case("c_reg_severe", faithfulness=0.95, answer_relevance=0.9, latency_ms=100.0),
            _make_case("c_improved", faithfulness=0.4, answer_relevance=0.5, latency_ms=250.0),
            _make_case("c_mixed", mrr=0.5, faithfulness=0.9, answer_relevance=0.9),
            _make_case("c_unchanged", faithfulness=0.8, answer_relevance=0.8),
            _make_case("c_recovered", status=EvalCaseStatus.FAILED, error="timeout"),
            _make_case("c_removed", faithfulness=0.7, answer_relevance=0.7),
        ],
    )
    target_run = _make_run(
        "run_target",
        name="Candidate Prompt v2",
        model="anthropic/claude-3.5-haiku",
        created_at=t0 + timedelta(minutes=10),
        cases=[
            _make_case("c_reg_mild", faithfulness=0.7, answer_relevance=0.85, latency_ms=150.0),
            _make_case("c_reg_severe", faithfulness=0.2, answer_relevance=0.3, latency_ms=180.0),
            _make_case(
                "c_improved",
                faithfulness=0.9,
                answer_relevance=0.9,
                latency_ms=110.0,
                answer="Improved grounded answer [1].",
            ),
            _make_case("c_mixed", mrr=1.0, faithfulness=0.5, answer_relevance=0.9),
            _make_case("c_unchanged", faithfulness=0.8, answer_relevance=0.8),
            _make_case("c_recovered", faithfulness=0.85, answer_relevance=0.85),
            _make_case("c_added", faithfulness=0.95, answer_relevance=0.95),
        ],
    )

    diff = build_eval_run_diff(base_run, target_run)

    assert diff.base_run.run_id == "run_base"
    assert diff.target_run.run_id == "run_target"
    assert diff.counts.total_cases == 8
    assert diff.counts.matched_cases == 6
    assert diff.counts.regressed_cases == 2
    assert diff.counts.improved_cases == 2
    assert diff.counts.mixed_cases == 1
    assert diff.counts.unchanged_cases == 1
    assert diff.counts.added_cases == 1
    assert diff.counts.removed_cases == 1

    # Priority order: regressed (worst first) -> mixed -> improved (best first) -> added/removed
    assert [c.case_id for c in diff.cases] == [
        "c_reg_severe",
        "c_reg_mild",
        "c_mixed",
        "c_recovered",
        "c_improved",
        "c_added",
        "c_removed",
        "c_unchanged",
    ]

    by_id = {c.case_id: c for c in diff.cases}
    assert by_id["c_reg_severe"].change_status == EvalCaseDiffStatus.REGRESSED
    assert "faithfulness" in by_id["c_reg_severe"].regressed_metrics
    assert by_id["c_reg_severe"].score_deltas["faithfulness"] == -0.75
    assert by_id["c_improved"].change_status == EvalCaseDiffStatus.IMPROVED
    assert by_id["c_improved"].latency_delta_ms == -140.0
    assert by_id["c_improved"].target_answer == "Improved grounded answer [1]."
    assert by_id["c_mixed"].change_status == EvalCaseDiffStatus.MIXED
    assert "mrr" in by_id["c_mixed"].improved_metrics
    assert "faithfulness" in by_id["c_mixed"].regressed_metrics
    assert by_id["c_recovered"].change_status == EvalCaseDiffStatus.IMPROVED
    assert by_id["c_added"].change_status == EvalCaseDiffStatus.ADDED
    assert by_id["c_removed"].change_status == EvalCaseDiffStatus.REMOVED
    assert by_id["c_unchanged"].change_status == EvalCaseDiffStatus.UNCHANGED

    assert "avg_faithfulness" in diff.available_metrics or "faithfulness" in diff.available_metrics
    assert "faithfulness" in diff.available_metrics
    assert "avg_faithfulness" in diff.metric_deltas


def test_build_eval_run_diff_supports_primary_metric_and_change_filter() -> None:
    """Filtering by primary_metric and change_filter narrows classification and results."""
    t0 = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    base_run = _make_run(
        "r1",
        name="Run 1",
        model="openai/gpt-4o-mini",
        created_at=t0,
        cases=[_make_case("c1", mrr=0.5, faithfulness=0.9)],
    )
    target_run = _make_run(
        "r2",
        name="Run 2",
        model="openai/gpt-4o-mini",
        created_at=t0 + timedelta(minutes=5),
        cases=[_make_case("c1", mrr=1.0, faithfulness=0.5)],
    )

    mrr_diff = build_eval_run_diff(
        base_run,
        target_run,
        primary_metric="mrr",
        change_filter=EvalCaseDiffStatus.IMPROVED,
    )
    assert mrr_diff.counts.improved_cases == 1
    assert mrr_diff.counts.regressed_cases == 0
    assert len(mrr_diff.cases) == 1
    assert mrr_diff.cases[0].change_status == EvalCaseDiffStatus.IMPROVED

    empty_filtered = build_eval_run_diff(
        base_run,
        target_run,
        primary_metric="mrr",
        change_filter=EvalCaseDiffStatus.REGRESSED,
    )
    assert empty_filtered.counts.improved_cases == 1
    assert empty_filtered.cases == []


def test_eval_run_diff_endpoint_returns_scoped_diff_and_enforces_isolation(tmp_path: Path) -> None:
    """GET /api/eval-runs/diff returns case diffs within tenant scope and 404 across tenants."""
    app = create_authed_app(db_path=str(tmp_path / "diff_api.db"))
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")
    store: EvalRunStore = app.state.eval_run_store

    def _persist(name: str, cases: list[EvalCaseResult]) -> str:
        run = store.create(
            name=name,
            corpus_id="corp_1",
            dataset_id="ds_1",
            model="openai/gpt-4o-mini",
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

    base_id = _persist(
        "Baseline",
        [
            _make_case("case_a", faithfulness=0.9, answer_relevance=0.9, latency_ms=100.0),
            _make_case("case_b", faithfulness=0.4, answer_relevance=0.5, latency_ms=200.0),
        ],
    )
    target_id = _persist(
        "Candidate",
        [
            _make_case("case_a", faithfulness=0.5, answer_relevance=0.6, latency_ms=160.0),
            _make_case("case_b", faithfulness=0.9, answer_relevance=0.95, latency_ms=110.0),
        ],
    )

    with TestClient(app) as client:
        resp = client.get(
            f"/api/eval-runs/diff?base_run_id={base_id}&target_run_id={target_id}",
            headers=alice_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["counts"]["improved_cases"] == 1
        assert body["counts"]["regressed_cases"] == 1
        assert body["cases"][0]["case_id"] == "case_a"
        assert body["cases"][0]["change_status"] == "regressed"
        assert body["cases"][1]["case_id"] == "case_b"
        assert body["cases"][1]["change_status"] == "improved"

        filtered = client.get(
            f"/api/eval-runs/diff?base_run_id={base_id}&target_run_id={target_id}"
            "&change_filter=regressed",
            headers=alice_headers,
        )
        assert filtered.status_code == 200
        assert [c["case_id"] for c in filtered.json()["cases"]] == ["case_a"]

        missing = client.get(
            f"/api/eval-runs/diff?base_run_id=eval_missing&target_run_id={target_id}",
            headers=alice_headers,
        )
        assert missing.status_code == 404

        cross_tenant = client.get(
            f"/api/eval-runs/diff?base_run_id={base_id}&target_run_id={target_id}",
            headers=bob_headers,
        )
        assert cross_tenant.status_code == 404
