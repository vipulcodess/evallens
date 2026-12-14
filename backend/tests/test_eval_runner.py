"""Unit and API tests for the async FastAPI evaluation runner and OpenRouter execution."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence

import httpx
from fastapi.testclient import TestClient

from app.models.eval_run import EvalCaseResult, EvalCaseStatus, EvalRunConfig
from app.services.eval_runner import compute_run_metrics
from app.services.llm import ChatMessage, LLMError, LLMStreamChunk, OpenRouterLLMProvider
from tests.auth_helpers import auth_headers, create_authed_app


def _seed_corpus_and_dataset(
    client: TestClient,
    headers: dict[str, str],
    *,
    corpus_id: str = "rag-eval",
    case_count: int = 3,
) -> tuple[str, list[str]]:
    """Ingest a multi-section document and create a matching golden eval dataset."""
    doc_bytes = (
        b"# Hybrid Retrieval\n"
        b"Reciprocal Rank Fusion merges dense embeddings and BM25 lexical rankings.\n\n"
        b"# Reranking\n"
        b"Cross-interaction rerankers refine top candidates before answer generation.\n\n"
        b"# Provenance\n"
        b"Inline bracketed citations link generated claims back to exact source chunks.\n"
    )
    ingest_resp = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("architecture.md", doc_bytes, "text/markdown")},
        data={"corpus_id": corpus_id, "chunk_size": "110", "chunk_overlap": "10"},
    )
    assert ingest_resp.status_code == 201
    chunk_ids = [chunk["id"] for chunk in ingest_resp.json()["chunks"]]
    assert len(chunk_ids) >= 2

    all_cases = [
        {
            "id": "case_rrf",
            "question": "How does Reciprocal Rank Fusion combine rankings?",
            "expected_answer": "It merges dense embeddings and BM25 lexical rankings.",
            "expected_source_chunk_ids": [chunk_ids[0]],
        },
        {
            "id": "case_rerank",
            "question": "What does the reranker do before answer generation?",
            "expected_answer": "It refines top candidate chunks before answer generation.",
            "expected_source_chunk_ids": [chunk_ids[min(1, len(chunk_ids) - 1)]],
        },
        {
            "id": "case_citations",
            "question": "How are generated claims linked back to source chunks?",
            "expected_answer": "Inline bracketed citations link claims to exact source chunks.",
            "expected_source_chunk_ids": [chunk_ids[-1]],
        },
    ]
    ds_resp = client.post(
        "/api/eval-datasets",
        headers=headers,
        json={
            "name": "Architecture Golden Set",
            "corpus_id": corpus_id,
            "cases": all_cases[:case_count],
        },
    )
    assert ds_resp.status_code == 201
    return ds_resp.json()["id"], chunk_ids


class _ConcurrencyTrackingLLMProvider:
    """Async fake LLM provider measuring peak concurrent calls and supporting delay."""

    def __init__(self, *, delay_seconds: float = 0.03) -> None:
        self._delay = delay_seconds
        self.in_flight = 0
        self.max_in_flight = 0
        self.seen_models: list[str | None] = []
        self._lock = asyncio.Lock()

    @property
    def provider_name(self) -> str:
        return "tracking-mock"

    @property
    def model_name(self) -> str:
        return "tracking/default"

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = (messages, temperature, max_tokens)
        async with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.seen_models.append(model)
        try:
            await asyncio.sleep(self._delay)
            yield LLMStreamChunk(delta="Grounded response [1].")
            yield LLMStreamChunk(prompt_tokens=30, completion_tokens=5, total_tokens=35)
        finally:
            async with self._lock:
                self.in_flight -= 1


class _PartialFailLLMProvider:
    """Async LLM provider failing on questions matching a substring."""

    def __init__(self, fail_substring: str) -> None:
        self._fail_substring = fail_substring

    @property
    def provider_name(self) -> str:
        return "partial-fail"

    @property
    def model_name(self) -> str:
        return "mock/partial"

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = (model, temperature, max_tokens)
        user_text = messages[-1].content
        question_section = user_text.split("\n\nQuestion:", maxsplit=1)[-1]
        if self._fail_substring in question_section:
            raise LLMError("OpenRouter rate limit 429 for case")
        yield LLMStreamChunk(delta="Answer from context [1].")
        yield LLMStreamChunk(prompt_tokens=20, completion_tokens=5, total_tokens=25)


def test_async_eval_runner_executes_against_openrouter_model_with_polling() -> None:
    """POST /api/eval-runs/execute schedules async OpenRouter execution and records results."""
    app = create_authed_app()
    headers = auth_headers(user_id="user_eval")
    captured_models: list[str] = []

    def mock_openrouter(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(str(body["model"]))
        sse = (
            'data: {"choices":[{"delta":{"content":"Verified answer grounded in chunk [1]."}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":60,"completion_tokens":8,'
            '"total_tokens":68,"cost":0.00042}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    app.state.llm_provider = OpenRouterLLMProvider(
        api_key="sk-or-test-key",
        model="openai/gpt-4o-mini",
        transport=httpx.MockTransport(mock_openrouter),
    )

    with TestClient(app) as client:
        dataset_id, _ = _seed_corpus_and_dataset(client, headers)

        exec_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "model": "anthropic/claude-3.5-sonnet",
                "config": {"top_k": 2, "max_concurrency": 2},
            },
        )
        assert exec_resp.status_code == 202
        initial = exec_resp.json()
        run_id = initial["id"]
        assert initial["dataset_id"] == dataset_id
        assert initial["corpus_id"] == "rag-eval"
        assert initial["model"] == "anthropic/claude-3.5-sonnet"
        assert initial["provider"] == "openrouter"
        assert initial["total_cases"] == 3
        assert initial["status"] in {"queued", "running", "completed"}

        # Poll GET /api/eval-runs/{run_id} until background task finishes.
        deadline = time.monotonic() + 5.0
        final_run = initial
        while final_run["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.02)
            poll = client.get(f"/api/eval-runs/{run_id}", headers=headers)
            assert poll.status_code == 200
            final_run = poll.json()

        assert final_run["status"] == "completed"
        assert final_run["completed_cases"] == 3
        assert final_run["failed_cases"] == 0
        assert final_run["started_at"] is not None
        assert final_run["completed_at"] is not None
        assert captured_models == ["anthropic/claude-3.5-sonnet"] * 3

        metrics = final_run["metrics"]
        assert metrics["total_cases"] == 3.0
        assert metrics["completed_cases"] == 3.0
        assert metrics["failed_cases"] == 0.0
        assert metrics["completion_rate"] == 1.0
        assert metrics["total_tokens"] == 204.0
        assert metrics["avg_tokens_per_case"] == 68.0
        assert metrics["citation_coverage_rate"] == 1.0
        assert metrics["invalid_citation_rate"] == 0.0
        assert metrics["total_cost_usd"] == 0.00126

        # Case order matches original dataset order and exposes full provenance.
        results_resp = client.get(f"/api/eval-runs/{run_id}/results", headers=headers)
        assert results_resp.status_code == 200
        results = results_resp.json()
        assert [item["case_id"] for item in results] == [
            "case_rrf",
            "case_rerank",
            "case_citations",
        ]
        for item in results:
            assert item["status"] == "completed"
            assert item["cited_indices"] == [1]
            assert len(item["cited_chunk_ids"]) == 1
            assert len(item["retrieved_chunks"]) >= 1
            assert item["ttft_ms"] is not None
            assert item["cost_usd"] == 0.00042


def test_eval_runner_respects_max_concurrency_and_supports_existing_run_trigger() -> None:
    """Runner bounds async concurrency and can trigger an existing queued run with overrides."""
    app = create_authed_app()
    headers = auth_headers(user_id="user_conc", org_id="org_lab")
    tracker = _ConcurrencyTrackingLLMProvider(delay_seconds=0.03)
    app.state.llm_provider = tracker

    with TestClient(app) as client:
        dataset_id, _ = _seed_corpus_and_dataset(client, headers, case_count=3)
        # Add 3 more cases so concurrency=2 is clearly exercised across 6 cases.
        ds = client.get(f"/api/eval-datasets/{dataset_id}", headers=headers).json()
        extra_cases = ds["cases"] + [
            {
                "id": f"case_extra_{i}",
                "question": f"How does hybrid retrieval handle query {i}?",
                "expected_answer": "Combines dense and BM25 scores.",
                "expected_source_chunk_ids": [],
            }
            for i in range(3)
        ]
        client.put(
            f"/api/eval-datasets/{dataset_id}",
            headers=headers,
            json={"cases": extra_cases},
        )

        created = client.post(
            "/api/eval-runs",
            headers=headers,
            json={
                "name": "Queued Benchmark",
                "corpus_id": "rag-eval",
                "dataset_id": dataset_id,
                "model": "openai/gpt-4o-mini",
            },
        )
        assert created.status_code == 201
        run_id = created.json()["id"]
        assert created.json()["status"] == "queued"

        triggered = client.post(
            f"/api/eval-runs/{run_id}/execute",
            headers=headers,
            json={
                "model": "google/gemini-2.0-flash-001",
                "config": {"max_concurrency": 2, "top_k": 2},
                "wait": True,
            },
        )
        assert triggered.status_code == 202
        body = triggered.json()
        assert body["status"] == "completed"
        assert body["model"] == "google/gemini-2.0-flash-001"
        assert body["completed_cases"] == 6
        assert tracker.max_in_flight == 2
        assert tracker.seen_models == ["google/gemini-2.0-flash-001"] * 6


def test_eval_runner_handles_partial_and_total_failures_and_empty_corpus() -> None:
    """Single-case LLM errors do not abort the run; total failures mark run failed."""
    app = create_authed_app()
    headers = auth_headers()
    app.state.llm_provider = _PartialFailLLMProvider(fail_substring="reranker")

    with TestClient(app) as client:
        dataset_id, _ = _seed_corpus_and_dataset(client, headers, case_count=3)

        partial_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "model": "meta-llama/llama-3.3-70b-instruct",
                "wait": True,
            },
        )
        assert partial_resp.status_code == 202
        partial_run = partial_resp.json()
        assert partial_run["status"] == "completed"
        assert partial_run["completed_cases"] == 2
        assert partial_run["failed_cases"] == 1
        assert partial_run["metrics"]["completion_rate"] == 0.6667

        by_id = {c["case_id"]: c for c in partial_run["case_results"]}
        assert by_id["case_rerank"]["status"] == "failed"
        assert "rate limit 429" in str(by_id["case_rerank"]["error"])
        assert by_id["case_rrf"]["status"] == "completed"

        # When every case fails, the run transitions to FAILED.
        app.state.llm_provider = _PartialFailLLMProvider(fail_substring="?")
        all_fail_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={"dataset_id": dataset_id, "model": "bad/model", "wait": True},
        )
        assert all_fail_resp.status_code == 202
        failed_run = all_fail_resp.json()
        assert failed_run["status"] == "failed"
        assert failed_run["completed_cases"] == 0
        assert failed_run["failed_cases"] == 3
        assert "rate limit 429" in str(failed_run["error"])

        # Executing against an empty corpus handles missing retrieval cleanly without error.
        empty_corpus_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "corpus_id": "nonexistent-corpus",
                "model": "openai/gpt-4o-mini",
                "wait": True,
            },
        )
        assert empty_corpus_resp.status_code == 202
        empty_corpus_run = empty_corpus_resp.json()
        assert empty_corpus_run["status"] == "completed"
        assert all(
            "could not find any relevant chunks" in c["generated_answer"].lower()
            for c in empty_corpus_run["case_results"]
        )


def test_eval_runner_validation_scoping_filters_and_cancellation() -> None:
    """Runner enforces tenant scoping, validates datasets, supports filters, and cancels runs."""
    app = create_authed_app()
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")

    with TestClient(app) as client:
        dataset_id, _ = _seed_corpus_and_dataset(client, alice_headers, case_count=2)

        # Cross-tenant dataset execution is rejected with 404.
        assert (
            client.post(
                "/api/eval-runs/execute",
                headers=bob_headers,
                json={"dataset_id": dataset_id, "model": "openai/gpt-4o-mini"},
            ).status_code
            == 404
        )

        # Missing dataset returns 404; empty dataset returns 400.
        assert (
            client.post(
                "/api/eval-runs/execute",
                headers=alice_headers,
                json={"dataset_id": "ds_missing", "model": "openai/gpt-4o-mini"},
            ).status_code
            == 404
        )
        empty_ds = client.post(
            "/api/eval-datasets",
            headers=alice_headers,
            json={"name": "Empty Set", "corpus_id": "rag-eval", "cases": []},
        ).json()
        assert (
            client.post(
                "/api/eval-runs/execute",
                headers=alice_headers,
                json={"dataset_id": empty_ds["id"], "model": "openai/gpt-4o-mini"},
            ).status_code
            == 400
        )

        # Inline execute=True without dataset_id fails schema validation (422).
        assert (
            client.post(
                "/api/eval-runs",
                headers=alice_headers,
                json={"name": "Missing Dataset", "execute": True},
            ).status_code
            == 422
        )

        # Inline execute=True with wait=True runs and completes immediately.
        inline_run = client.post(
            "/api/eval-runs",
            headers=alice_headers,
            json={
                "name": "Inline Local Eval",
                "corpus_id": "rag-eval",
                "dataset_id": dataset_id,
                "model": "openai/gpt-4o-mini",
                "execute": True,
                "wait": True,
            },
        )
        assert inline_run.status_code == 201
        assert inline_run.json()["status"] == "completed"

        # Query filters by dataset_id and status work accurately.
        filtered = client.get(
            f"/api/eval-runs?dataset_id={dataset_id}&status=completed",
            headers=alice_headers,
        )
        assert filtered.status_code == 200
        assert len(filtered.json()) == 1

        # Slow run can be cancelled mid-flight and returns 409 if already running or finished.
        app.state.llm_provider = _ConcurrencyTrackingLLMProvider(delay_seconds=0.35)
        slow_resp = client.post(
            "/api/eval-runs/execute",
            headers=alice_headers,
            json={
                "dataset_id": dataset_id,
                "model": "anthropic/claude-3.5-sonnet",
                "config": {"max_concurrency": 1},
            },
        )
        assert slow_resp.status_code == 202
        slow_id = slow_resp.json()["id"]

        # Triggering an already-running run returns 409 Conflict.
        assert (
            client.post(f"/api/eval-runs/{slow_id}/execute", headers=alice_headers).status_code
            == 409
        )

        cancelled = client.post(f"/api/eval-runs/{slow_id}/cancel", headers=alice_headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"

        # Cancelling an already-cancelled run returns 409.
        assert (
            client.post(f"/api/eval-runs/{slow_id}/cancel", headers=alice_headers).status_code
            == 409
        )


def test_compute_run_metrics_and_config_validation() -> None:
    """compute_run_metrics aggregates latency, p95, tokens, cost, and citation rates."""
    assert compute_run_metrics([]) == {}

    cfg = EvalRunConfig(top_k=3, max_concurrency=2)
    assert cfg.top_k == 3

    results = [
        EvalCaseResult(
            case_id="c1",
            question="Q1",
            expected_answer="A1",
            status=EvalCaseStatus.COMPLETED,
            cited_indices=[1],
            invalid_indices=[],
            latency_ms=100.0,
            retrieval_latency_ms=20.0,
            generation_latency_ms=80.0,
            ttft_ms=30.0,
            prompt_tokens=40,
            completion_tokens=10,
            total_tokens=50,
            cost_usd=0.001,
        ),
        EvalCaseResult(
            case_id="c2",
            question="Q2",
            expected_answer="A2",
            status=EvalCaseStatus.COMPLETED,
            cited_indices=[],
            invalid_indices=[9],
            latency_ms=200.0,
            retrieval_latency_ms=30.0,
            generation_latency_ms=170.0,
            ttft_ms=50.0,
            prompt_tokens=60,
            completion_tokens=20,
            total_tokens=80,
            cost_usd=0.002,
        ),
    ]
    metrics = compute_run_metrics(results)
    assert metrics["avg_latency_ms"] == 150.0
    assert metrics["p95_latency_ms"] == 195.0
    assert metrics["avg_ttft_ms"] == 40.0
    assert metrics["total_tokens"] == 130.0
    assert metrics["total_cost_usd"] == 0.003
    assert metrics["citation_coverage_rate"] == 0.5
    assert metrics["invalid_citation_rate"] == 0.5
