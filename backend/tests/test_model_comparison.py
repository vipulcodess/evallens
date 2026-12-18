"""Tests for side-by-side OpenRouter model comparison matrix service and API."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.models.eval_run import (
    ComparisonAggregation,
    ComparisonSortBy,
    CostSource,
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunRecord,
    EvalRunStatus,
)
from app.services.eval_judge import LLMEvalJudge
from app.services.eval_runner import compute_run_metrics
from app.services.llm import OpenRouterLLMProvider
from app.services.model_comparison import (
    build_model_comparison_matrix,
    estimate_query_cost_usd,
)
from tests.auth_helpers import auth_headers, create_authed_app


def _make_case(
    case_id: str,
    *,
    latency_ms: float,
    faithfulness: float,
    relevance: float,
    recall: float,
    mrr: float = 1.0,
    prompt_tokens: int = 200,
    completion_tokens: int = 50,
    cost_usd: float | None = None,
) -> EvalCaseResult:
    overall = round((faithfulness + relevance + recall) / 3.0, 4)
    return EvalCaseResult(
        case_id=case_id,
        question=f"Question {case_id}?",
        expected_answer=f"Expected {case_id}.",
        generated_answer=f"Answer {case_id} [1].",
        status=EvalCaseStatus.COMPLETED,
        cited_indices=[1],
        latency_ms=latency_ms,
        retrieval_latency_ms=10.0,
        generation_latency_ms=max(0.0, latency_ms - 10.0),
        ttft_ms=min(latency_ms, 40.0),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=cost_usd,
        scores={
            "mrr": mrr,
            "recall_at_k": mrr,
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "context_recall": recall,
            "judge_overall": overall,
        },
    )


def _make_run(
    run_id: str,
    *,
    model: str,
    cases: list[EvalCaseResult],
    created_at: datetime,
    dataset_id: str = "ds_1",
    corpus_id: str = "corp_1",
) -> EvalRunRecord:
    return EvalRunRecord(
        id=run_id,
        name=f"Benchmark · {model}",
        corpus_id=corpus_id,
        dataset_id=dataset_id,
        model=model,
        provider="openrouter",
        status=EvalRunStatus.COMPLETED,
        scope_key="user:alice",
        created_by="alice",
        config=EvalRunConfig(top_k=5),
        total_cases=len(cases),
        completed_cases=len(cases),
        failed_cases=0,
        metrics=compute_run_metrics(cases),
        case_results=cases,
        created_at=created_at,
        completed_at=created_at + timedelta(seconds=2),
    )


def test_comparison_matrix_computes_accuracy_p95_cost_per_1k_and_pareto() -> None:
    """Comparison matrix computes measured/estimated cost/1k, Pareto frontier, and sorts."""
    now = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)

    # Model A: Highest accuracy (0.95), slower p95 (900ms), highest measured cost ($2.50 / 1k)
    sonnet_run = _make_run(
        "run_sonnet",
        model="anthropic/claude-3.5-sonnet",
        created_at=now,
        cases=[
            _make_case(
                "c1",
                latency_ms=420.0,
                faithfulness=0.95,
                relevance=0.95,
                recall=0.95,
                cost_usd=0.0020,
            ),
            _make_case(
                "c2",
                latency_ms=900.0,
                faithfulness=0.95,
                relevance=0.95,
                recall=0.95,
                cost_usd=0.0030,
            ),
        ],
    )

    # Model B: Fastest p95 (180ms), strong accuracy (0.88), low estimated cost (no cost_usd set)
    flash_run = _make_run(
        "run_flash",
        model="google/gemini-2.5-flash",
        created_at=now + timedelta(minutes=1),
        cases=[
            _make_case(
                "c1",
                latency_ms=120.0,
                faithfulness=0.88,
                relevance=0.88,
                recall=0.88,
                prompt_tokens=400,
                completion_tokens=100,
                cost_usd=None,
            ),
            _make_case(
                "c2",
                latency_ms=180.0,
                faithfulness=0.88,
                relevance=0.88,
                recall=0.88,
                prompt_tokens=400,
                completion_tokens=100,
                cost_usd=None,
            ),
        ],
    )

    # Model C: Dominated by Flash (lower accuracy 0.72, slower p95 450ms, higher cost $1.20 / 1k)
    dominated_run = _make_run(
        "run_haiku_old",
        model="anthropic/claude-3.5-haiku",
        created_at=now + timedelta(minutes=2),
        cases=[
            _make_case(
                "c1",
                latency_ms=300.0,
                faithfulness=0.72,
                relevance=0.72,
                recall=0.72,
                cost_usd=0.0012,
            ),
            _make_case(
                "c2",
                latency_ms=450.0,
                faithfulness=0.72,
                relevance=0.72,
                recall=0.72,
                cost_usd=0.0012,
            ),
        ],
    )

    matrix = build_model_comparison_matrix(
        [sonnet_run, flash_run, dominated_run],
        dataset_id="ds_1",
        sort_by=ComparisonSortBy.ACCURACY,
    )

    assert matrix.summary.total_models == 3
    assert matrix.summary.total_runs_analyzed == 3
    assert matrix.summary.best_accuracy_model == "anthropic/claude-3.5-sonnet"
    assert matrix.summary.fastest_p95_model == "google/gemini-2.5-flash"
    assert matrix.summary.lowest_cost_model == "google/gemini-2.5-flash"
    assert set(matrix.summary.pareto_optimal_models) == {
        "anthropic/claude-3.5-sonnet",
        "google/gemini-2.5-flash",
    }

    # Sorted by accuracy descending
    assert [row.model for row in matrix.models] == [
        "anthropic/claude-3.5-sonnet",
        "google/gemini-2.5-flash",
        "anthropic/claude-3.5-haiku",
    ]

    sonnet_row, flash_row, haiku_row = matrix.models
    assert sonnet_row.accuracy_pct == 95.0
    assert sonnet_row.cost_source == CostSource.MEASURED
    assert sonnet_row.cost_per_1k_queries_usd == 2.5
    assert sonnet_row.is_pareto_optimal is True
    assert "Top Accuracy" in sonnet_row.badges

    # Flash cost estimated from OpenRouter pricing: (400*0.15 + 100*0.60)/1M * 1000 = $0.12 / 1k
    assert flash_row.cost_source == CostSource.ESTIMATED
    assert flash_row.cost_per_1k_queries_usd == 0.12
    assert flash_row.p95_latency_ms == 177.0
    assert flash_row.is_pareto_optimal is True
    assert "Fastest p95" in flash_row.badges
    assert "Lowest Cost" in flash_row.badges

    assert haiku_row.is_pareto_optimal is False
    assert "Pareto Optimal" not in haiku_row.badges

    # Sorting by p95 latency puts Flash first
    by_latency = build_model_comparison_matrix(
        [sonnet_run, flash_run, dominated_run],
        dataset_id="ds_1",
        sort_by=ComparisonSortBy.P95_LATENCY,
    )
    assert by_latency.models[0].model == "google/gemini-2.5-flash"
    assert by_latency.models[-1].model == "anthropic/claude-3.5-sonnet"

    # Sorting by cost/1k puts Flash ($0.12) before Haiku ($1.20) before Sonnet ($2.50)
    by_cost = build_model_comparison_matrix(
        [sonnet_run, flash_run, dominated_run],
        dataset_id="ds_1",
        sort_by=ComparisonSortBy.COST_PER_1K,
    )
    assert [r.model for r in by_cost.models] == [
        "google/gemini-2.5-flash",
        "anthropic/claude-3.5-haiku",
        "anthropic/claude-3.5-sonnet",
    ]


def test_comparison_matrix_latest_vs_average_aggregation_and_free_pricing() -> None:
    """Average aggregation combines runs per model while latest picks only the newest run."""
    t0 = datetime(2026, 12, 18, 8, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)

    r_old = _make_run(
        "run_old",
        model="meta-llama/llama-3.3-70b-instruct:free",
        created_at=t0,
        cases=[
            _make_case("c1", latency_ms=100.0, faithfulness=0.6, relevance=0.6, recall=0.6),
        ],
    )
    r_new = _make_run(
        "run_new",
        model="meta-llama/llama-3.3-70b-instruct:free",
        created_at=t1,
        cases=[
            _make_case("c1", latency_ms=300.0, faithfulness=0.9, relevance=0.9, recall=0.9),
        ],
    )

    latest_matrix = build_model_comparison_matrix(
        [r_old, r_new],
        aggregation=ComparisonAggregation.LATEST,
    )
    assert len(latest_matrix.models) == 1
    latest_row = latest_matrix.models[0]
    assert latest_row.run_count == 1
    assert latest_row.latest_run_id == "run_new"
    assert latest_row.accuracy_score == 0.9
    assert latest_row.p95_latency_ms == 300.0
    assert latest_row.cost_per_1k_queries_usd == 0.0
    assert latest_row.cost_source == CostSource.ESTIMATED

    avg_matrix = build_model_comparison_matrix(
        [r_old, r_new],
        aggregation=ComparisonAggregation.AVERAGE,
    )
    avg_row = avg_matrix.models[0]
    assert avg_row.run_count == 2
    assert avg_row.total_cases == 2
    assert avg_row.accuracy_score == 0.75
    assert avg_row.avg_latency_ms == 200.0
    # Combined latencies [100.0, 300.0] -> p95 = 100 + 0.95 * (300 - 100) = 290.0
    assert avg_row.p95_latency_ms == 290.0
    assert estimate_query_cost_usd("unknown/model", prompt_tokens=100, completion_tokens=50) is None


def test_compare_execute_and_matrix_api_endpoints(tmp_path: Path) -> None:
    """Multi-model OpenRouter benchmark execution populates scoped comparison matrix API."""
    db_file = str(tmp_path / "compare_api.db")
    app = create_authed_app(db_path=db_file)
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")

    async def model_transport_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requested_model = str(body["model"])
        if "sonnet" in requested_model:
            await asyncio.sleep(0.03)
            answer = "RRF combines dense and sparse rankings with high precision [1]."
            usage = {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "cost": 0.002,
            }
        else:
            await asyncio.sleep(0.005)
            answer = "RRF combines dense and sparse rankings [1]."
            usage = {
                "prompt_tokens": 120,
                "completion_tokens": 20,
                "total_tokens": 140,
                "cost": 0.0002,
            }

        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': answer}}]})}\n\n"
            f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    async def judge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system_prompt = str(body["messages"][0]["content"])
        user_prompt = str(body["messages"][1]["content"])
        is_sonnet = "high precision" in user_prompt
        if "Faithfulness" in system_prompt:
            content = json.dumps({"claims": [], "score": 0.96 if is_sonnet else 0.82})
        elif "Answer Relevance" in system_prompt:
            content = json.dumps(
                {"score": 0.94 if is_sonnet else 0.84, "addresses_question": True, "reason": "Good"}
            )
        else:
            content = json.dumps({"facts": [], "score": 0.95 if is_sonnet else 0.80})
        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,'
            '"total_tokens":15,"cost":0.00005}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    app.state.llm_provider = OpenRouterLLMProvider(
        api_key="sk-or-test",
        transport=httpx.MockTransport(model_transport_handler),
    )
    app.state.eval_judge = LLMEvalJudge(
        OpenRouterLLMProvider(
            api_key="sk-or-judge",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(judge_handler),
        )
    )

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/api/documents/ingest",
            headers=alice_headers,
            files={
                "file": (
                    "rag.md",
                    b"# Hybrid Search\nRRF merges dense vector search and BM25 rankings.\n",
                    "text/markdown",
                )
            },
            data={"corpus_id": "bench-corpus"},
        )
        assert ingest_resp.status_code == 201
        chunk_id = ingest_resp.json()["chunks"][0]["id"]

        ds_resp = client.post(
            "/api/eval-datasets",
            headers=alice_headers,
            json={
                "name": "Model Shootout",
                "corpus_id": "bench-corpus",
                "cases": [
                    {
                        "id": "case_1",
                        "question": "What does RRF merge?",
                        "expected_answer": "Dense vector search and BM25 rankings.",
                        "expected_source_chunk_ids": [chunk_id],
                    },
                    {
                        "id": "case_2",
                        "question": "Explain hybrid search in EvalLens.",
                        "expected_answer": "It uses RRF over dense and BM25 rankings.",
                        "expected_source_chunk_ids": [chunk_id],
                    },
                ],
            },
        )
        assert ds_resp.status_code == 201
        dataset_id = ds_resp.json()["id"]

        bench_resp = client.post(
            "/api/eval-runs/compare/execute",
            headers=alice_headers,
            json={
                "dataset_id": dataset_id,
                "name_prefix": "Shootout",
                "models": [
                    "anthropic/claude-3.5-sonnet",
                    "openai/gpt-4o-mini",
                ],
                "config": {"top_k": 3, "judge_enabled": True},
                "wait": True,
            },
        )
        assert bench_resp.status_code == 202
        bench = bench_resp.json()
        assert bench["dataset_id"] == dataset_id
        assert len(bench["runs"]) == 2
        assert all(run["status"] == "completed" for run in bench["runs"])

        comparison = bench["comparison"]
        assert comparison is not None
        assert comparison["summary"]["total_models"] == 2
        assert comparison["summary"]["best_accuracy_model"] == "anthropic/claude-3.5-sonnet"
        assert comparison["summary"]["fastest_p95_model"] == "openai/gpt-4o-mini"
        assert comparison["summary"]["lowest_cost_model"] == "openai/gpt-4o-mini"

        sonnet_row = next(
            r for r in comparison["models"] if r["model"] == "anthropic/claude-3.5-sonnet"
        )
        mini_row = next(r for r in comparison["models"] if r["model"] == "openai/gpt-4o-mini")
        assert sonnet_row["accuracy_score"] > mini_row["accuracy_score"]
        assert sonnet_row["cost_per_1k_queries_usd"] == 2.0
        assert mini_row["cost_per_1k_queries_usd"] == 0.2
        assert mini_row["p95_latency_ms"] < sonnet_row["p95_latency_ms"]

        # GET /api/eval-runs/compare reflects persisted runs and supports sort_by & filters
        get_resp = client.get(
            f"/api/eval-runs/compare?dataset_id={dataset_id}&sort_by=cost_per_1k",
            headers=alice_headers,
        )
        assert get_resp.status_code == 200
        matrix = get_resp.json()
        assert [row["model"] for row in matrix["models"]] == [
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-sonnet",
        ]
        assert len(matrix["catalog_models"]) >= 5

        # Tenant isolation: Bob sees empty comparison matrix
        bob_resp = client.get(
            f"/api/eval-runs/compare?dataset_id={dataset_id}",
            headers=bob_headers,
        )
        assert bob_resp.status_code == 200
        assert bob_resp.json()["summary"]["total_models"] == 0
        assert bob_resp.json()["models"] == []

        # Missing dataset returns 404
        missing_resp = client.post(
            "/api/eval-runs/compare/execute",
            headers=alice_headers,
            json={
                "dataset_id": "missing_ds",
                "models": ["openai/gpt-4o-mini"],
            },
        )
        assert missing_resp.status_code == 404
