"""Comprehensive tests for deterministic retrieval metrics, LLM/local judge, and run scoring."""

import json
import math
from collections.abc import AsyncIterator, Sequence

import httpx
import pytest

from app.models.eval_run import (
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunRecord,
    EvalRunStatus,
    JudgeMetricDetail,
)
from app.services.eval_judge import (
    EvalJudgeError,
    LLMEvalJudge,
    LocalEvalJudge,
    _clamp_score,
    _evaluate_verdict_list,
    _extract_json_object,
    _overall_score,
)
from app.services.eval_run_store import compute_metric_deltas
from app.services.eval_runner import _percentile, compute_run_metrics
from app.services.llm import ChatMessage, LLMStreamChunk, OpenRouterLLMProvider
from app.services.model_comparison import _resolve_accuracy, estimate_query_cost_usd
from app.services.retrieval_metrics import evaluate_case_retrieval
from app.services.run_diff import _compute_net_score_delta


class _SequenceLLMProvider:
    """Mock LLM provider returning canned responses per call in order."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    @property
    def provider_name(self) -> str:
        return "mock-seq"

    @property
    def model_name(self) -> str:
        return "mock/judge"

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = (messages, model, temperature, max_tokens)
        payload = self._responses[self._idx]
        self._idx += 1
        yield LLMStreamChunk(delta=payload)
        yield LLMStreamChunk(
            prompt_tokens=15, completion_tokens=10, total_tokens=25, cost_usd=0.0001
        )


def test_retrieval_metrics_top_k_cutoffs_and_perfect_vs_partial_recall() -> None:
    """evaluate_case_retrieval handles top_k=1, top_k=10, precision, and partial recall."""
    # top_k=1 with hit at rank 1 against 2 expected chunks -> mrr=1.0, recall=0.5, precision=1.0
    scores_k1, detail_k1 = evaluate_case_retrieval(["c1", "c2"], ["c1", "c2"], top_k=1)
    assert detail_k1 is not None
    assert detail_k1.mrr == 1.0
    assert detail_k1.recall_at_1 == 0.5
    assert detail_k1.recall_at_k == 0.5
    assert detail_k1.precision_at_k == 1.0
    assert detail_k1.hit_at_k == 1.0
    assert detail_k1.recall_at_3 is None
    assert scores_k1 == {
        "mrr": 1.0,
        "recall_at_k": 0.5,
        "recall_at_1": 0.5,
        "hit_at_k": 1.0,
    }

    # top_k=10 with hit at rank 8 -> MRR = 1/8 = 0.125, recall_at_10 = 1.0
    retrieved_10 = [f"miss_{i}" for i in range(1, 8)] + ["target", "miss_9", "miss_10"]
    scores_k10, detail_k10 = evaluate_case_retrieval(["target"], retrieved_10, top_k=10)
    assert detail_k10 is not None
    assert detail_k10.first_hit_rank == 8
    assert detail_k10.mrr == 0.125
    assert detail_k10.recall_at_1 == 0.0
    assert detail_k10.recall_at_3 == 0.0
    assert detail_k10.recall_at_5 == 0.0
    assert detail_k10.recall_at_10 == 1.0
    assert detail_k10.precision_at_k == 0.1
    assert scores_k10["recall_at_10"] == 1.0


async def test_local_eval_judge_numeric_mismatch_empty_inputs_and_abstention() -> None:
    """LocalEvalJudge enforces numeric consistency, empty/stopword handling, and abstention."""
    judge = LocalEvalJudge()

    # Wrong numeric value fails faithfulness even when surrounding vocabulary overlaps.
    num_mismatch = await judge.evaluate_case(
        question="What is the p95 latency target?",
        generated_answer="The p95 latency target is 250 milliseconds under peak load [1].",
        expected_answer="The p95 latency target is 120 milliseconds under peak load.",
        contexts=["The p95 latency target is 120 milliseconds under peak load."],
    )
    assert num_mismatch.faithfulness is not None
    assert num_mismatch.faithfulness.score == 0.0
    assert num_mismatch.faithfulness.supported_claims == 0
    assert num_mismatch.faithfulness.total_claims == 1

    # Empty generated answer scores 0.0 across faithfulness and relevance.
    empty_answer = await judge.evaluate_case(
        question="What is RRF?",
        generated_answer="   [1]  ",
        expected_answer="RRF combines rankings.",
        contexts=["RRF combines rankings."],
    )
    assert empty_answer.faithfulness is not None and empty_answer.faithfulness.score == 0.0
    assert empty_answer.answer_relevance is not None and empty_answer.answer_relevance.score == 0.0
    assert empty_answer.context_recall is not None and empty_answer.context_recall.score == 1.0

    # Non-abstention claim without any context chunks scores 0.0 faithfulness.
    ungrounded_no_ctx = await judge.evaluate_case(
        question="What is the SLA?",
        generated_answer="The SLA guarantees 99.99% uptime.",
        expected_answer="",
        contexts=[],
    )
    assert ungrounded_no_ctx.faithfulness is not None
    assert ungrounded_no_ctx.faithfulness.score == 0.0
    assert ungrounded_no_ctx.faithfulness.total_claims == 1
    assert ungrounded_no_ctx.context_recall is not None
    assert ungrounded_no_ctx.context_recall.score == 0.0

    # Abstention even when contexts exist scores 1.0 faithfulness and 0.0 relevance.
    abstain_with_ctx = await judge.evaluate_case(
        question="What is the budget?",
        generated_answer="Not enough information in the provided context to state the budget.",
        expected_answer="The budget is $10,000.",
        contexts=["Unrelated architecture notes."],
    )
    assert abstain_with_ctx.faithfulness is not None and abstain_with_ctx.faithfulness.score == 1.0
    assert (
        abstain_with_ctx.answer_relevance is not None
        and abstain_with_ctx.answer_relevance.score == 0.0
    )

    # Stopword-only answer yields 0.0 relevance.
    stopword_only = await judge.evaluate_case(
        question="How does BM25 work?",
        generated_answer="It is the one that can be with this.",
        expected_answer="BM25 scores term frequency.",
        contexts=["BM25 scores term frequency."],
    )
    assert stopword_only.answer_relevance is not None
    assert stopword_only.answer_relevance.score == 0.0


def test_eval_judge_json_extraction_clamping_and_verdict_list_helpers() -> None:
    """Helper functions normalize JSON fences/prose, clamp scores, and compute verdict fractions."""
    # Extracts JSON embedded inside prose or markdown fences.
    fenced = 'Sure, here is the verdict:\n```JSON\n{"score": 0.85, "reason": "ok"}\n```'
    assert _extract_json_object(fenced) == {"score": 0.85, "reason": "ok"}

    prose_wrapped = 'Evaluation result: {"score": 0.5, "claims": []} Thank you.'
    assert _extract_json_object(prose_wrapped) == {"score": 0.5, "claims": []}

    for bad in ("", "   ", "no braces here", "{bad: json}", '["not", "an", "object"]'):
        with pytest.raises(EvalJudgeError):
            _extract_json_object(bad)

    # _clamp_score handles bool, int, float, numeric str, garbage str, None.
    assert _clamp_score(True) == 1.0
    assert _clamp_score(False) == 0.0
    assert _clamp_score(1.5) == 1.0
    assert _clamp_score(-0.2) == 0.0
    assert _clamp_score("0.66666") == 0.6667
    assert _clamp_score("nan-text", default=0.25) == 0.25
    assert _clamp_score(None, default=0.1) == 0.1

    # _evaluate_verdict_list prefers fraction of verdicts over LLM's reported summary score.
    score, supported, total = _evaluate_verdict_list(
        {
            "claims": [
                {"claim": "A", "supported": True},
                {"claim": "B", "supported": False},
                {"claim": "C", "supported": True},
            ],
            "score": 0.99,  # intentionally inconsistent with 2/3
        },
        list_key="claims",
        verdict_key="supported",
    )
    assert score == 0.6667
    assert supported == 2
    assert total == 3

    # Empty verdict list falls back to clamped score.
    fb_score, fb_sup, fb_tot = _evaluate_verdict_list(
        {"claims": [], "score": 1.4},
        list_key="claims",
        verdict_key="supported",
    )
    assert fb_score == 1.0
    assert fb_sup is None
    assert fb_tot is None

    assert _overall_score(None, None, None) is None
    assert _overall_score(JudgeMetricDetail(score=0.8), None, JudgeMetricDetail(score=0.5)) == 0.65


async def test_llm_eval_judge_verdict_fraction_override_and_boolean_relevance_fallback() -> None:
    """LLMEvalJudge overrides summary scores with claim/fact fractions and checks model."""
    provider = _SequenceLLMProvider(
        [
            # Faithfulness: 1/2 supported despite raw score=0.9
            json.dumps(
                {
                    "claims": [
                        {"claim": "A", "supported": True},
                        {"claim": "B", "supported": False},
                    ],
                    "score": 0.9,
                }
            ),
            # Answer Relevance: omits numeric score, uses addresses_question=True -> 1.0
            json.dumps({"addresses_question": True, "reason": "On topic."}),
            # Context Recall: 2/3 attributed -> 0.6667
            json.dumps(
                {
                    "facts": [
                        {"fact": "F1", "attributed": True},
                        {"fact": "F2", "attributed": True},
                        {"fact": "F3", "attributed": False},
                    ],
                    "score": 0.1,
                }
            ),
        ]
    )
    judge = LLMEvalJudge(provider)
    result = await judge.evaluate_case(
        question="Q?",
        generated_answer="Claim A. Claim B.",
        expected_answer="F1. F2. F3.",
        contexts=["Context covering Claim A, F1, F2."],
    )

    assert result.faithfulness is not None
    assert result.faithfulness.score == 0.5
    assert "1/2 claims supported" in result.faithfulness.reason
    assert result.answer_relevance is not None
    assert result.answer_relevance.score == 1.0
    assert result.context_recall is not None
    assert result.context_recall.score == 0.6667
    assert "2/3 expected facts" in result.context_recall.reason
    assert result.overall_score == round((0.5 + 1.0 + 0.6667) / 3.0, 4)
    assert result.judge_tokens == 75
    assert result.judge_cost_usd == 0.0003

    with pytest.raises(ValueError, match="judge_model"):
        await LLMEvalJudge(
            OpenRouterLLMProvider(
                api_key="sk-test",
                model="openai/gpt-4o-mini",
                transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
            ),
            default_model=" ",
        ).evaluate_case(
            question="Q",
            generated_answer="A",
            expected_answer="E",
            contexts=["C"],
            judge_model="   ",
        )


def test_percentile_and_compute_run_metrics_aggregation_edge_cases() -> None:
    """compute_run_metrics handles empty, all-failed, TTFT, judge costs, and p95 interpolation."""
    assert compute_run_metrics([]) == {}
    assert _percentile([], 0.95) == 0.0
    assert _percentile([42.0], 0.95) == 42.0
    # [10, 20, 30, 40, 50]: pos = 0.95 * 4 = 3.8 -> 40 + 0.8 * (50 - 40) = 48.0
    assert math.isclose(_percentile([50.0, 10.0, 40.0, 20.0, 30.0], 0.95), 48.0, rel_tol=1e-9)

    all_failed = [
        EvalCaseResult(
            case_id="f1",
            question="Q1",
            expected_answer="A1",
            status=EvalCaseStatus.FAILED,
            error="timeout",
        ),
        EvalCaseResult(
            case_id="f2",
            question="Q2",
            expected_answer="A2",
            status=EvalCaseStatus.FAILED,
            error="rate limit",
        ),
    ]
    failed_metrics = compute_run_metrics(all_failed)
    assert failed_metrics["total_cases"] == 2.0
    assert failed_metrics["completed_cases"] == 0.0
    assert failed_metrics["failed_cases"] == 2.0
    assert failed_metrics["completion_rate"] == 0.0
    assert failed_metrics["avg_latency_ms"] == 0.0
    assert "total_cost_usd" not in failed_metrics
    assert "avg_ttft_ms" not in failed_metrics

    mixed = [
        EvalCaseResult(
            case_id="c1",
            question="Q1",
            expected_answer="A1",
            expected_source_chunk_ids=["k1"],
            retrieved_chunk_ids=["k1", "k2"],
            status=EvalCaseStatus.COMPLETED,
            latency_ms=100.0,
            retrieval_latency_ms=15.0,
            generation_latency_ms=85.0,
            ttft_ms=20.0,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            cost_usd=0.001,
            cited_indices=[1],
            invalid_indices=[],
            scores={"faithfulness": 1.0, "judge_overall": 0.9},
        ),
        EvalCaseResult(
            case_id="c2",
            question="Q2",
            expected_answer="A2",
            status=EvalCaseStatus.COMPLETED,
            latency_ms=200.0,
            retrieval_latency_ms=25.0,
            generation_latency_ms=175.0,
            ttft_ms=40.0,
            prompt_tokens=150,
            completion_tokens=30,
            total_tokens=180,
            cost_usd=0.002,
            cited_indices=[],
            invalid_indices=[9],
            scores={"faithfulness": 0.5, "judge_overall": 0.6},
        ),
        EvalCaseResult(
            case_id="c3",
            question="Q3",
            expected_answer="A3",
            status=EvalCaseStatus.FAILED,
            error="upstream 502",
        ),
    ]
    m = compute_run_metrics(mixed)
    assert m["total_cases"] == 3.0
    assert m["completed_cases"] == 2.0
    assert m["failed_cases"] == 1.0
    assert m["completion_rate"] == 0.6667
    assert m["avg_latency_ms"] == 150.0
    assert m["p95_latency_ms"] == 195.0
    assert m["avg_ttft_ms"] == 30.0
    assert m["total_tokens"] == 300.0
    assert m["avg_tokens_per_case"] == 150.0
    assert m["total_cost_usd"] == 0.003
    assert m["citation_coverage_rate"] == 0.5
    assert m["invalid_citation_rate"] == 0.5
    # Fallback retrieval score computed for c1 only
    assert m["retrieval_eval_cases"] == 1.0
    assert m["mrr"] == 1.0
    assert m["avg_faithfulness"] == 0.75
    assert m["avg_judge_score"] == 0.75


def test_metric_deltas_net_delta_and_accuracy_resolution_cascade() -> None:
    """Metric deltas classify directions, avoid double counting, and fall back cleanly."""
    # Empty previous -> empty deltas
    assert compute_metric_deltas({"mrr": 0.9}, None) == ({}, [], [])

    deltas, regressed, improved = compute_metric_deltas(
        current={
            "avg_judge_score": 0.85,  # higher is better -> improved
            "mrr": 0.70,  # higher is better -> regressed
            "p95_latency_ms": 180.0,  # lower is better -> improved
            "total_cost_usd": 0.05,  # lower is better -> regressed
            "total_cases": 10.0,  # neutral -> neither
            "faithfulness": 0.8000001,  # within epsilon -> neither
        },
        previous={
            "avg_judge_score": 0.75,
            "mrr": 0.85,
            "p95_latency_ms": 240.0,
            "total_cost_usd": 0.02,
            "total_cases": 5.0,
            "faithfulness": 0.80,
        },
    )
    assert math.isclose(deltas["avg_judge_score"], 0.1, rel_tol=1e-6)
    assert math.isclose(deltas["mrr"], -0.15, rel_tol=1e-6)
    assert math.isclose(deltas["p95_latency_ms"], -60.0, rel_tol=1e-6)
    assert set(improved) == {"avg_judge_score", "p95_latency_ms"}
    assert set(regressed) == {"mrr", "total_cost_usd"}

    # _compute_net_score_delta skips judge_overall when constituent judge metrics are present
    assert _compute_net_score_delta({}) is None
    net = _compute_net_score_delta(
        {
            "judge_overall": 0.99,  # ignored because constituents exist
            "faithfulness": 0.2,
            "answer_relevance": 0.4,
        }
    )
    assert net == 0.3

    # _resolve_accuracy fallback hierarchy
    assert _resolve_accuracy({"avg_judge_score": 0.91, "mrr": 0.5}, 1.0) == (0.91, "judge_overall")
    assert _resolve_accuracy(
        {"avg_faithfulness": 0.8, "avg_context_recall": 0.6, "mrr": 0.5},
        1.0,
    ) == (0.7, "judge_partial")
    assert _resolve_accuracy({"mrr": 0.75, "recall_at_k": 0.9}, 1.0) == (0.75, "retrieval_mrr")
    assert _resolve_accuracy({"recall_at_k": 0.88}, 1.0) == (0.88, "retrieval_recall_at_k")
    assert _resolve_accuracy({}, 0.66667) == (0.6667, "completion_rate")

    # OpenRouter pricing helper sanity for free / unknown / catalog models
    free_cost = estimate_query_cost_usd(
        "meta-llama/llama-3.3-70b-instruct:free",
        prompt_tokens=1000,
        completion_tokens=500,
    )
    assert free_cost == 0.0
    unknown_cost = estimate_query_cost_usd(
        "unknown/model",
        prompt_tokens=1000,
        completion_tokens=500,
    )
    assert unknown_cost is None
    gpt_cost = estimate_query_cost_usd(
        "openai/gpt-4o-mini",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
    )
    assert gpt_cost is not None and math.isclose(gpt_cost, 0.75, rel_tol=1e-9)

    # Keep EvalRunRecord / EvalRunStatus imported cleanly if needed in assertions
    dummy_run = EvalRunRecord(
        id="r1",
        name="n",
        corpus_id="c",
        model="m",
        scope_key="u:1",
        created_by="1",
        status=EvalRunStatus.COMPLETED,
    )
    assert dummy_run.status == EvalRunStatus.COMPLETED
