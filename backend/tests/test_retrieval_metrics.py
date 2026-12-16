"""Unit and API tests for deterministic retrieval metrics (MRR, Recall@K) alongside judge scores."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.models.eval_run import EvalCaseResult, EvalCaseStatus
from app.services.eval_judge import LLMEvalJudge
from app.services.eval_runner import compute_run_metrics
from app.services.llm import OpenRouterLLMProvider
from app.services.retrieval_metrics import evaluate_case_retrieval
from tests.auth_helpers import auth_headers, create_authed_app


def test_evaluate_case_retrieval_mrr_recall_cutoffs_and_edge_cases() -> None:
    """evaluate_case_retrieval computes MRR, Recall@K/1/3/5/10, Hit@K, and diagnostics."""
    # Unannotated case (no expected_source_chunk_ids) yields empty scores and None detail.
    empty_scores, empty_detail = evaluate_case_retrieval([], ["c1", "c2"], top_k=5)
    assert empty_scores == {}
    assert empty_detail is None

    # Multi-target retrieval with hits at rank 2 and rank 4 under top_k=5 (c3 at rank 6 excluded).
    scores, detail = evaluate_case_retrieval(
        ["c1", "c2", "c3"],
        ["c0", "c2", "c8", "c1", "c9", "c3"],
        top_k=5,
    )
    assert detail is not None
    assert detail.k == 5
    assert detail.first_hit_rank == 2
    assert detail.mrr == 0.5
    assert detail.recall_at_1 == 0.0
    assert detail.recall_at_3 == 0.3333
    assert detail.recall_at_5 == 0.6667
    assert detail.recall_at_10 is None
    assert detail.recall_at_k == 0.6667
    assert detail.hit_at_k == 1.0
    assert detail.precision_at_k == 0.4
    assert detail.matched_chunk_ids == ["c2", "c1"]
    assert detail.missed_chunk_ids == ["c3"]
    assert detail.expected_count == 3
    assert detail.retrieved_count == 5
    assert scores == {
        "mrr": 0.5,
        "recall_at_k": 0.6667,
        "recall_at_1": 0.0,
        "hit_at_k": 1.0,
        "recall_at_3": 0.3333,
        "recall_at_5": 0.6667,
    }

    # Whitespace and duplicate IDs are normalized without inflating recall or counts.
    _, norm_detail = evaluate_case_retrieval(
        [" c1 ", "c2", "c1", ""],
        ["c2", " c2 ", "c1"],
        top_k=5,
    )
    assert norm_detail is not None
    assert norm_detail.expected_count == 2
    assert norm_detail.retrieved_count == 2
    assert norm_detail.recall_at_k == 1.0
    assert norm_detail.precision_at_k == 1.0

    # Smaller top_k=2 truncates beyond cutoff and omits recall_at_3 / recall_at_5.
    k2_scores, k2_detail = evaluate_case_retrieval(
        ["c3"],
        ["c1", "c2", "c3"],
        top_k=2,
    )
    assert k2_detail is not None
    assert k2_detail.mrr == 0.0
    assert k2_detail.recall_at_k == 0.0
    assert k2_detail.first_hit_rank is None
    assert k2_detail.missed_chunk_ids == ["c3"]
    assert k2_detail.recall_at_3 is None
    assert "recall_at_3" not in k2_scores
    assert "recall_at_5" not in k2_scores

    # Empty retrieval against non-empty golden chunks scores 0.0.
    miss_scores, miss_detail = evaluate_case_retrieval(["c1", "c2"], [], top_k=10)
    assert miss_detail is not None
    assert miss_detail.mrr == 0.0
    assert miss_detail.recall_at_k == 0.0
    assert miss_detail.recall_at_10 == 0.0
    assert miss_detail.precision_at_k == 0.0
    assert miss_detail.missed_chunk_ids == ["c1", "c2"]
    assert miss_scores["mrr"] == 0.0
    assert miss_scores["recall_at_10"] == 0.0

    with pytest.raises(ValueError, match="top_k"):
        evaluate_case_retrieval(["c1"], ["c1"], top_k=0)


def test_compute_run_metrics_aggregates_retrieval_and_judge_scores_together() -> None:
    """compute_run_metrics averages MRR/Recall@K over evaluable completed cases alongside judge."""
    c1_scores, c1_retrieval = evaluate_case_retrieval(["c1"], ["c1", "c2"], top_k=3)
    c1_scores["faithfulness"] = 1.0
    c1_scores["answer_relevance"] = 0.9
    c1_scores["context_recall"] = 1.0
    c1_scores["judge_overall"] = 0.9667

    results = [
        EvalCaseResult(
            case_id="case_1",
            question="Q1",
            expected_answer="A1",
            expected_source_chunk_ids=["c1"],
            retrieved_chunk_ids=["c1", "c2"],
            status=EvalCaseStatus.COMPLETED,
            scores=c1_scores,
            retrieval=c1_retrieval,
        ),
        # Unannotated case should not dilute MRR/Recall@K averages.
        EvalCaseResult(
            case_id="case_unannotated",
            question="Q2",
            expected_answer="A2",
            expected_source_chunk_ids=[],
            retrieved_chunk_ids=["c9"],
            status=EvalCaseStatus.COMPLETED,
            scores={"faithfulness": 0.5, "judge_overall": 0.5},
        ),
        # Raw EvalCaseResult without pre-populated scores falls back cleanly.
        EvalCaseResult(
            case_id="case_raw",
            question="Q3",
            expected_answer="A3",
            expected_source_chunk_ids=["c5", "c6"],
            retrieved_chunk_ids=["c0", "c5", "c8"],
            status=EvalCaseStatus.COMPLETED,
            scores={"faithfulness": 0.8, "judge_overall": 0.8},
        ),
        # Failed case is excluded from completed averages.
        EvalCaseResult(
            case_id="case_failed",
            question="Q4",
            expected_answer="A4",
            expected_source_chunk_ids=["c7"],
            retrieved_chunk_ids=["c7"],
            status=EvalCaseStatus.FAILED,
            error="timeout",
        ),
    ]

    metrics = compute_run_metrics(results)
    # Evaluable completed cases: case_1 (mrr=1.0, recall_at_k=1.0, recall_at_1=1.0, hit=1.0)
    # and case_raw (mrr=0.5, recall_at_k=0.5, recall_at_1=0.0, hit=1.0).
    assert metrics["retrieval_eval_cases"] == 2.0
    assert metrics["mrr"] == 0.75
    assert metrics["recall_at_k"] == 0.75
    assert metrics["recall_at_1"] == 0.5
    assert metrics["hit_at_k"] == 1.0
    assert metrics["avg_faithfulness"] == round((1.0 + 0.5 + 0.8) / 3.0, 4)
    assert metrics["avg_judge_score"] == round((0.9667 + 0.5 + 0.8) / 3.0, 4)


def test_eval_run_api_persists_mrr_and_recall_alongside_llm_judge_scores() -> None:
    """Executed eval runs expose deterministic MRR/Recall@K alongside LLM-judge scores."""
    app = create_authed_app()
    headers = auth_headers(user_id="user_ret_metrics")

    def mock_judge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system_prompt = str(body["messages"][0]["content"])
        if "Faithfulness" in system_prompt:
            content = '{"claims":[{"claim":"supported","supported":true}],"score":1.0}'
        elif "Answer Relevance" in system_prompt:
            content = '{"score":0.95,"addresses_question":true,"reason":"Direct."}'
        else:
            content = '{"facts":[{"fact":"present","attributed":true}],"score":1.0}'
        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"
            'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":10,'
            '"total_tokens":30,"cost":0.0001}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    app.state.eval_judge = LLMEvalJudge(
        OpenRouterLLMProvider(
            api_key="sk-or-judge",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(mock_judge_handler),
        )
    )

    with TestClient(app) as client:
        doc_bytes = (
            b"# Hybrid Search\n"
            b"Reciprocal Rank Fusion combines dense embeddings and BM25 lexical rankings.\n\n"
            b"# Reranking\n"
            b"Cross-interaction rerankers score query-passage pairs for top-rank precision.\n"
        )
        ingest_resp = client.post(
            "/api/documents/ingest",
            headers=headers,
            files={"file": ("retrieval.md", doc_bytes, "text/markdown")},
            data={"corpus_id": "metrics-corpus", "chunk_size": "120", "chunk_overlap": "10"},
        )
        assert ingest_resp.status_code == 201
        chunk_ids = [chunk["id"] for chunk in ingest_resp.json()["chunks"]]
        assert len(chunk_ids) >= 2

        ds_resp = client.post(
            "/api/eval-datasets",
            headers=headers,
            json={
                "name": "Retrieval + Judge Suite",
                "corpus_id": "metrics-corpus",
                "cases": [
                    {
                        "id": "c_hit",
                        "question": "How does Reciprocal Rank Fusion combine rankings?",
                        "expected_answer": (
                            "It combines dense embeddings and BM25 lexical rankings."
                        ),
                        "expected_source_chunk_ids": [chunk_ids[0]],
                    },
                    {
                        "id": "c_miss",
                        "question": "What does the cross-interaction reranker score?",
                        "expected_answer": "It scores query-passage pairs for top-rank precision.",
                        "expected_source_chunk_ids": ["nonexistent_chunk_id"],
                    },
                    {
                        "id": "c_unannotated",
                        "question": "What does hybrid search combine?",
                        "expected_answer": "Dense embeddings and BM25.",
                        "expected_source_chunk_ids": [],
                    },
                ],
            },
        )
        assert ds_resp.status_code == 201
        dataset_id = ds_resp.json()["id"]

        # 1. Execute with both deterministic retrieval metrics and LLM judge enabled.
        run_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "model": "local-grounded-v1",
                "config": {"top_k": 3, "judge_enabled": True},
                "wait": True,
            },
        )
        assert run_resp.status_code == 202
        run_data = run_resp.json()
        assert run_data["status"] == "completed"

        metrics = run_data["metrics"]
        # c_hit -> mrr=1.0, recall=1.0; c_miss -> mrr=0.0, recall=0.0; c_unannotated excluded.
        assert metrics["retrieval_eval_cases"] == 2.0
        assert metrics["mrr"] == 0.5
        assert metrics["recall_at_k"] == 0.5
        assert metrics["recall_at_1"] == 0.5
        assert metrics["recall_at_3"] == 0.5
        assert metrics["hit_at_k"] == 0.5
        assert metrics["avg_faithfulness"] == 1.0
        assert metrics["avg_answer_relevance"] == 0.95
        assert metrics["avg_context_recall"] == 1.0

        by_id = {c["case_id"]: c for c in run_data["case_results"]}
        assert by_id["c_hit"]["scores"]["mrr"] == 1.0
        assert by_id["c_hit"]["scores"]["recall_at_k"] == 1.0
        assert by_id["c_hit"]["scores"]["faithfulness"] == 1.0
        assert by_id["c_hit"]["retrieval"]["first_hit_rank"] == 1
        assert by_id["c_hit"]["retrieval"]["matched_chunk_ids"] == [chunk_ids[0]]
        assert by_id["c_hit"]["retrieval"]["missed_chunk_ids"] == []

        assert by_id["c_miss"]["scores"]["mrr"] == 0.0
        assert by_id["c_miss"]["scores"]["recall_at_k"] == 0.0
        assert by_id["c_miss"]["scores"]["faithfulness"] == 1.0
        assert by_id["c_miss"]["retrieval"]["first_hit_rank"] is None
        assert by_id["c_miss"]["retrieval"]["missed_chunk_ids"] == ["nonexistent_chunk_id"]

        assert by_id["c_unannotated"]["retrieval"] is None
        assert "mrr" not in by_id["c_unannotated"]["scores"]
        assert by_id["c_unannotated"]["scores"]["faithfulness"] == 1.0

        # 2. Execute with judge_enabled=False, verify deterministic metrics, then judge post-hoc.
        unjudged_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "model": "local-grounded-v1",
                "config": {"top_k": 3, "judge_enabled": False},
                "wait": True,
            },
        )
        assert unjudged_resp.status_code == 202
        unjudged = unjudged_resp.json()
        assert unjudged["metrics"]["mrr"] == 0.5
        assert unjudged["metrics"]["recall_at_k"] == 0.5
        assert "avg_faithfulness" not in unjudged["metrics"]

        judged_resp = client.post(
            f"/api/eval-runs/{unjudged['id']}/judge",
            headers=headers,
        )
        assert judged_resp.status_code == 200
        judged = judged_resp.json()
        assert judged["metrics"]["mrr"] == 0.5
        assert judged["metrics"]["recall_at_k"] == 0.5
        assert judged["metrics"]["avg_faithfulness"] == 1.0
        assert judged["case_results"][0]["scores"]["mrr"] == 1.0
        assert judged["case_results"][0]["scores"]["faithfulness"] == 1.0
        assert judged["case_results"][0]["retrieval"]["first_hit_rank"] == 1

        # 3. Empty corpus yields 0.0 deterministic retrieval scores for annotated cases.
        empty_resp = client.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "corpus_id": "empty-corpus",
                "model": "local-grounded-v1",
                "config": {"top_k": 3, "judge_enabled": False},
                "wait": True,
            },
        )
        assert empty_resp.status_code == 202
        empty_run = empty_resp.json()
        assert empty_run["metrics"]["retrieval_eval_cases"] == 2.0
        assert empty_run["metrics"]["mrr"] == 0.0
        assert empty_run["metrics"]["recall_at_k"] == 0.0
        empty_by_id = {c["case_id"]: c for c in empty_run["case_results"]}
        assert empty_by_id["c_hit"]["retrieval"]["retrieved_count"] == 0
        assert empty_by_id["c_hit"]["retrieval"]["missed_chunk_ids"] == [chunk_ids[0]]
