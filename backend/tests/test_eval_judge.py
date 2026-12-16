"""Unit and API tests for LLM-as-a-judge metrics (Faithfulness, Relevance, Context Recall)."""

import json
from collections.abc import AsyncIterator, Sequence

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.services.eval_judge import (
    EvalJudgeError,
    LLMEvalJudge,
    LocalEvalJudge,
    build_eval_judge,
)
from app.services.llm import ChatMessage, LLMError, LLMStreamChunk, OpenRouterLLMProvider
from tests.auth_helpers import auth_headers, create_authed_app


def _make_mock_judge_provider(
    *,
    captured_requests: list[dict[str, object]] | None = None,
    faithfulness_json: str | None = None,
    relevance_json: str | None = None,
    recall_json: str | None = None,
    cost_per_call: float = 0.00015,
) -> OpenRouterLLMProvider:
    """Create a MockTransport-backed OpenRouterLLMProvider returning metric-specific JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if captured_requests is not None:
            captured_requests.append(body)

        system_prompt = str(body["messages"][0]["content"])
        if "Faithfulness" in system_prompt:
            content = faithfulness_json or json.dumps(
                {
                    "claims": [
                        {
                            "claim": "RRF combines dense and BM25 rankings.",
                            "supported": True,
                            "reason": "Explicitly stated in chunk [1].",
                        },
                        {
                            "claim": "It requires GPU training.",
                            "supported": False,
                            "reason": "Not mentioned in context.",
                        },
                    ],
                    "score": 0.5,
                    "reason": "1 of 2 claims supported.",
                }
            )
        elif "Answer Relevance" in system_prompt:
            content = relevance_json or (
                "```json\n"
                '{"score": 0.92, "addresses_question": true, '
                '"reason": "Directly answers how RRF combines rankings."}\n'
                "```"
            )
        elif "Context Recall" in system_prompt:
            content = recall_json or json.dumps(
                {
                    "facts": [
                        {
                            "fact": "Merges dense embeddings",
                            "attributed": True,
                            "reason": "Present in [1].",
                        },
                        {
                            "fact": "Merges BM25 lexical rankings",
                            "attributed": True,
                            "reason": "Present in [1].",
                        },
                    ],
                    "score": 1.0,
                    "reason": "All expected facts appear in retrieved chunks.",
                }
            )
        else:
            content = '{"score": 0.0}'

        usage_chunk = json.dumps(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 20,
                    "total_tokens": 60,
                    "cost": cost_per_call,
                },
            }
        )
        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"
            f"data: {usage_chunk}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    return OpenRouterLLMProvider(
        api_key="sk-or-judge-test",
        model="openai/gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )


class _BrokenJudgeLLM:
    """Fake LLM provider raising LLMError on every call."""

    @property
    def provider_name(self) -> str:
        return "broken-mock"

    @property
    def model_name(self) -> str:
        return "broken/judge"

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = (messages, model, temperature, max_tokens)
        if False:
            yield LLMStreamChunk()
        raise LLMError("judge upstream timeout")


async def test_local_eval_judge_distinguishes_grounded_hallucinated_and_empty_cases() -> None:
    """LocalEvalJudge scores groundedness, answer relevance, and context recall accurately."""
    judge = LocalEvalJudge()
    contexts = [
        "Reciprocal Rank Fusion merges dense vector embeddings and BM25 lexical rankings.",
        "Cross-interaction rerankers refine the top 20 candidates before answer synthesis.",
    ]

    good = await judge.evaluate_case(
        question="How does Reciprocal Rank Fusion combine rankings?",
        generated_answer=(
            "Reciprocal Rank Fusion merges dense vector embeddings and BM25 lexical rankings [1]."
        ),
        expected_answer="It merges dense vector embeddings and BM25 lexical rankings.",
        contexts=contexts,
    )
    assert good.judge_provider == "local"
    assert good.faithfulness is not None and good.faithfulness.score == 1.0
    assert good.answer_relevance is not None and good.answer_relevance.score >= 0.8
    assert good.context_recall is not None and good.context_recall.score == 1.0
    assert good.overall_score is not None and good.overall_score >= 0.9

    hallucinated = await judge.evaluate_case(
        question="How does Reciprocal Rank Fusion combine rankings?",
        generated_answer=(
            "Reciprocal Rank Fusion merges dense vector embeddings and BM25 lexical rankings [1]. "
            "Quantum satellites process 999 terabytes in orbit."
        ),
        expected_answer=(
            "It merges dense vector embeddings and BM25 lexical rankings. "
            "Weights can also tune retrieval balance."
        ),
        contexts=[contexts[0]],
    )
    assert hallucinated.faithfulness is not None
    assert hallucinated.faithfulness.supported_claims == 1
    assert hallucinated.faithfulness.total_claims == 2
    assert hallucinated.faithfulness.score == 0.5
    assert hallucinated.context_recall is not None
    assert hallucinated.context_recall.score == 0.5

    off_topic = await judge.evaluate_case(
        question="How does Reciprocal Rank Fusion combine rankings?",
        generated_answer="Bananas grow well in tropical climates.",
        expected_answer="It merges dense embeddings and BM25 rankings.",
        contexts=contexts,
    )
    assert off_topic.faithfulness is not None and off_topic.faithfulness.score == 0.0
    assert off_topic.answer_relevance is not None and off_topic.answer_relevance.score == 0.0

    abstention = await judge.evaluate_case(
        question="What is the SLA?",
        generated_answer="I could not find any relevant chunks in the indexed corpus.",
        expected_answer="The SLA is 99.9% uptime.",
        contexts=[],
    )
    assert abstention.faithfulness is not None and abstention.faithfulness.score == 1.0
    assert abstention.answer_relevance is not None and abstention.answer_relevance.score == 0.0
    assert abstention.context_recall is not None and abstention.context_recall.score == 0.0


async def test_llm_eval_judge_parses_structured_verdicts_and_tracks_usage() -> None:
    """LLMEvalJudge calls all 3 metric prompts, parses JSON/fences, and aggregates usage."""
    captured: list[dict[str, object]] = []
    provider = _make_mock_judge_provider(captured_requests=captured)
    judge = LLMEvalJudge(provider, default_model="openai/gpt-4o-mini")

    result = await judge.evaluate_case(
        question="How does RRF combine rankings?",
        generated_answer="RRF combines dense and BM25 rankings [1]. It requires GPU training.",
        expected_answer="It merges dense embeddings and BM25 lexical rankings.",
        contexts=["Reciprocal Rank Fusion merges dense embeddings and BM25 lexical rankings."],
        judge_model="anthropic/claude-3.5-sonnet",
    )

    assert len(captured) == 3
    assert all(req["model"] == "anthropic/claude-3.5-sonnet" for req in captured)
    assert result.judge_provider == "openrouter"
    assert result.judge_model == "anthropic/claude-3.5-sonnet"
    assert result.faithfulness is not None
    assert result.faithfulness.score == 0.5
    assert result.faithfulness.supported_claims == 1
    assert result.faithfulness.total_claims == 2
    assert result.answer_relevance is not None
    assert result.answer_relevance.score == 0.92
    assert result.context_recall is not None
    assert result.context_recall.score == 1.0
    assert result.overall_score == round((0.5 + 0.92 + 1.0) / 3.0, 4)
    assert result.judge_tokens == 180
    assert result.judge_cost_usd == 0.00045


async def test_llm_eval_judge_clamps_scores_and_raises_on_malformed_or_failed_calls() -> None:
    """LLMEvalJudge clamps out-of-bounds scores and raises EvalJudgeError on bad JSON/errors."""
    clamped_provider = _make_mock_judge_provider(
        faithfulness_json='{"claims": [], "score": 1.8, "reason": "clamped high"}',
        relevance_json='{"score": -0.4, "reason": "clamped low"}',
        recall_json='{"facts": [], "score": "0.75"}',
    )
    clamped = await LLMEvalJudge(clamped_provider).evaluate_case(
        question="What is RRF?",
        generated_answer="RRF merges rankings.",
        expected_answer="RRF merges rankings.",
        contexts=["RRF merges rankings."],
    )
    assert clamped.faithfulness is not None and clamped.faithfulness.score == 1.0
    assert clamped.answer_relevance is not None and clamped.answer_relevance.score == 0.0
    assert clamped.context_recall is not None and clamped.context_recall.score == 0.75

    bad_json_provider = _make_mock_judge_provider(relevance_json="not json at all")
    with pytest.raises(EvalJudgeError, match="valid JSON"):
        await LLMEvalJudge(bad_json_provider).evaluate_case(
            question="What is RRF?",
            generated_answer="RRF merges rankings.",
            expected_answer="RRF merges rankings.",
            contexts=["RRF merges rankings."],
        )

    with pytest.raises(EvalJudgeError, match="Judge LLM request failed"):
        await LLMEvalJudge(_BrokenJudgeLLM()).evaluate_case(
            question="What is RRF?",
            generated_answer="RRF merges rankings.",
            expected_answer="RRF merges rankings.",
            contexts=["RRF merges rankings."],
        )


def test_build_eval_judge_factory_modes() -> None:
    """build_eval_judge selects LocalEvalJudge or LLMEvalJudge based on settings."""
    assert isinstance(
        build_eval_judge(Settings(eval_judge_provider="auto", openrouter_api_key="")),
        LocalEvalJudge,
    )
    assert isinstance(
        build_eval_judge(Settings(eval_judge_provider="local", openrouter_api_key="sk-or-test")),
        LocalEvalJudge,
    )
    llm_judge = build_eval_judge(
        Settings(
            eval_judge_provider="auto",
            openrouter_api_key="sk-or-test",
            eval_judge_model="openai/gpt-4o",
        )
    )
    assert isinstance(llm_judge, LLMEvalJudge)
    assert llm_judge.model_name == "openai/gpt-4o"

    with pytest.raises(ValueError, match="EVALLENS_OPENROUTER_API_KEY"):
        build_eval_judge(Settings(eval_judge_provider="llm", openrouter_api_key=""))


def test_eval_run_api_executes_llm_judge_and_supports_post_hoc_scoring() -> None:
    """POST /api/eval-runs/execute & /{run_id}/judge compute and persist judge metrics."""
    app = create_authed_app()
    alice_headers = auth_headers(user_id="user_judge_alice")
    bob_headers = auth_headers(user_id="user_judge_bob")

    judge_requests: list[dict[str, object]] = []
    app.state.eval_judge = LLMEvalJudge(
        _make_mock_judge_provider(captured_requests=judge_requests),
        default_model="openai/gpt-4o-mini",
    )

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/api/documents/ingest",
            headers=alice_headers,
            files={
                "file": (
                    "rag.md",
                    (
                        b"# RRF\n"
                        b"Reciprocal Rank Fusion merges dense embeddings and "
                        b"BM25 lexical rankings.\n"
                    ),
                    "text/markdown",
                )
            },
            data={"corpus_id": "judge-corpus"},
        )
        assert ingest_resp.status_code == 201
        chunk_id = ingest_resp.json()["chunks"][0]["id"]

        ds_resp = client.post(
            "/api/eval-datasets",
            headers=alice_headers,
            json={
                "name": "Judge Golden Set",
                "corpus_id": "judge-corpus",
                "cases": [
                    {
                        "id": "c_rrf",
                        "question": "How does RRF merge rankings?",
                        "expected_answer": "It merges dense embeddings and BM25 lexical rankings.",
                        "expected_source_chunk_ids": [chunk_id],
                    }
                ],
            },
        )
        assert ds_resp.status_code == 201
        dataset_id = ds_resp.json()["id"]

        # 1. Execute with LLM-as-a-judge enabled (default).
        exec_resp = client.post(
            "/api/eval-runs/execute",
            headers=alice_headers,
            json={
                "dataset_id": dataset_id,
                "model": "local-grounded-v1",
                "config": {"judge_model": "openai/gpt-4o"},
                "wait": True,
            },
        )
        assert exec_resp.status_code == 202
        run_data = exec_resp.json()
        assert run_data["status"] == "completed"
        assert len(judge_requests) == 3
        assert all(req["model"] == "openai/gpt-4o" for req in judge_requests)

        metrics = run_data["metrics"]
        assert metrics["avg_faithfulness"] == 0.5
        assert metrics["avg_answer_relevance"] == 0.92
        assert metrics["avg_context_recall"] == 1.0
        assert metrics["avg_judge_score"] == round((0.5 + 0.92 + 1.0) / 3.0, 4)
        assert metrics["total_judge_tokens"] == 180.0
        assert metrics["total_judge_cost_usd"] == 0.00045

        case_res = run_data["case_results"][0]
        assert case_res["scores"]["faithfulness"] == 0.5
        assert case_res["scores"]["answer_relevance"] == 0.92
        assert case_res["scores"]["context_recall"] == 1.0
        assert case_res["judge"]["judge_model"] == "openai/gpt-4o"
        assert case_res["judge"]["faithfulness"]["supported_claims"] == 1
        assert case_res["judge"]["faithfulness"]["total_claims"] == 2

        # 2. Execute with judge_enabled=False, then score post-hoc via /{run_id}/judge.
        judge_requests.clear()
        unjudged_resp = client.post(
            "/api/eval-runs/execute",
            headers=alice_headers,
            json={
                "dataset_id": dataset_id,
                "model": "local-grounded-v1",
                "config": {"judge_enabled": False},
                "wait": True,
            },
        )
        assert unjudged_resp.status_code == 202
        unjudged = unjudged_resp.json()
        unjudged_scores = unjudged["case_results"][0]["scores"]
        for judge_key in ("faithfulness", "answer_relevance", "context_recall", "judge_overall"):
            assert judge_key not in unjudged_scores
        assert unjudged_scores["mrr"] == 1.0
        assert unjudged_scores["recall_at_k"] == 1.0
        assert unjudged["case_results"][0]["judge"] is None
        assert "avg_faithfulness" not in unjudged["metrics"]
        assert unjudged["metrics"]["mrr"] == 1.0
        assert unjudged["metrics"]["recall_at_k"] == 1.0
        assert judge_requests == []

        # Cross-tenant judge request is rejected with 404.
        assert (
            client.post(f"/api/eval-runs/{unjudged['id']}/judge", headers=bob_headers).status_code
            == 404
        )
        # Blank judge_model override is rejected with 422.
        assert (
            client.post(
                f"/api/eval-runs/{unjudged['id']}/judge",
                headers=alice_headers,
                json={"judge_model": "   "},
            ).status_code
            == 422
        )

        scored_resp = client.post(
            f"/api/eval-runs/{unjudged['id']}/judge",
            headers=alice_headers,
            json={"judge_model": "anthropic/claude-3.7-sonnet"},
        )
        assert scored_resp.status_code == 200
        scored = scored_resp.json()
        assert scored["metrics"]["avg_faithfulness"] == 0.5
        assert scored["metrics"]["avg_answer_relevance"] == 0.92
        assert scored["metrics"]["avg_context_recall"] == 1.0
        assert scored["case_results"][0]["judge"]["judge_model"] == "anthropic/claude-3.7-sonnet"

        # 3. Judge failure during execution degrades gracefully without losing generated output.
        app.state.eval_judge = LLMEvalJudge(_BrokenJudgeLLM())
        resilient_resp = client.post(
            "/api/eval-runs/execute",
            headers=alice_headers,
            json={"dataset_id": dataset_id, "model": "local-grounded-v1", "wait": True},
        )
        assert resilient_resp.status_code == 202
        resilient = resilient_resp.json()
        assert resilient["status"] == "completed"
        assert resilient["completed_cases"] == 1
        assert resilient["case_results"][0]["generated_answer"] != ""
        resilient_scores = resilient["case_results"][0]["scores"]
        for judge_key in ("faithfulness", "answer_relevance", "context_recall", "judge_overall"):
            assert judge_key not in resilient_scores
        assert resilient_scores["mrr"] == 1.0
        assert resilient_scores["recall_at_k"] == 1.0
        assert "judge upstream timeout" in str(resilient["case_results"][0]["judge"]["error"])
