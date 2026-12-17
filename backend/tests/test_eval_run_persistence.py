"""Tests for SQLite persistence of eval runs, per-question scores, and regression tracking."""

import json
import sqlite3
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.models.eval_run import (
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunStatus,
)
from app.services.eval_judge import LLMEvalJudge
from app.services.eval_run_store import EvalRunStore
from app.services.eval_runner import compute_run_metrics
from app.services.llm import OpenRouterLLMProvider
from tests.auth_helpers import auth_headers, create_authed_app


def _make_mock_judge(faithfulness: float, relevance: float, recall: float) -> LLMEvalJudge:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system_prompt = str(body["messages"][0]["content"])
        if "Faithfulness" in system_prompt:
            content = json.dumps({"claims": [], "score": faithfulness})
        elif "Answer Relevance" in system_prompt:
            content = json.dumps(
                {
                    "score": relevance,
                    "addresses_question": relevance >= 0.5,
                    "reason": "Checked.",
                }
            )
        else:
            content = json.dumps({"facts": [], "score": recall})
        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"
            'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":5,'
            '"total_tokens":20,"cost":0.0001}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    return LLMEvalJudge(
        OpenRouterLLMProvider(
            api_key="sk-or-judge-test",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(handler),
        )
    )


def test_eval_runs_and_case_scores_persist_across_app_restarts(tmp_path: Path) -> None:
    """Eval runs, case results, and per-question scores survive app restarts in SQLite."""
    db_file = tmp_path / "evallens_persist.db"
    headers = auth_headers(user_id="user_persist", org_id="org_persist")

    # Session 1: ingest corpus, create dataset, run evaluation with judge.
    app1 = create_authed_app(db_path=str(db_file))
    app1.state.eval_judge = _make_mock_judge(faithfulness=0.9, relevance=0.95, recall=1.0)

    with TestClient(app1) as client1:
        ingest_resp = client1.post(
            "/api/documents/ingest",
            headers=headers,
            files={
                "file": (
                    "guide.md",
                    b"# Hybrid Search\nRRF merges dense embeddings and BM25 lexical rankings.\n",
                    "text/markdown",
                )
            },
            data={"corpus_id": "persist-corpus"},
        )
        assert ingest_resp.status_code == 201
        chunk_id = ingest_resp.json()["chunks"][0]["id"]

        ds_resp = client1.post(
            "/api/eval-datasets",
            headers=headers,
            json={
                "name": "Persistence Suite",
                "corpus_id": "persist-corpus",
                "cases": [
                    {
                        "id": "case_rrf_persist",
                        "question": "What does RRF merge?",
                        "expected_answer": "Dense embeddings and BM25 lexical rankings.",
                        "expected_source_chunk_ids": [chunk_id],
                    }
                ],
            },
        )
        assert ds_resp.status_code == 201
        dataset_id = ds_resp.json()["id"]

        exec_resp = client1.post(
            "/api/eval-runs/execute",
            headers=headers,
            json={
                "dataset_id": dataset_id,
                "model": "local-grounded-v1",
                "config": {"top_k": 3, "judge_enabled": True},
                "wait": True,
            },
        )
        assert exec_resp.status_code == 202
        created_run = exec_resp.json()
        run_id = created_run["id"]
        assert created_run["status"] == "completed"
        assert created_run["metrics"]["mrr"] == 1.0
        assert created_run["metrics"]["avg_faithfulness"] == 0.9

    # Verify normalized SQLite tables were populated directly on disk.
    with sqlite3.connect(db_file) as conn:
        run_count = conn.execute(
            "SELECT COUNT(*) FROM eval_runs WHERE id = ?", (run_id,)
        ).fetchone()
        case_count = conn.execute(
            "SELECT COUNT(*) FROM eval_case_results WHERE run_id = ?", (run_id,)
        ).fetchone()
        score_rows = conn.execute(
            "SELECT metric_name, score FROM eval_case_scores WHERE run_id = ? AND case_id = ?",
            (run_id, "case_rrf_persist"),
        ).fetchall()
        assert run_count is not None and run_count[0] == 1
        assert case_count is not None and case_count[0] == 1
        persisted_scores = {str(name): float(val) for name, val in score_rows}
        assert persisted_scores["mrr"] == 1.0
        assert persisted_scores["faithfulness"] == 0.9
        assert persisted_scores["answer_relevance"] == 0.95
        assert persisted_scores["context_recall"] == 1.0

    # Session 2: brand new FastAPI app pointing at the same SQLite DB file.
    app2 = create_authed_app(db_path=str(db_file))
    app2.state.eval_judge = _make_mock_judge(faithfulness=0.75, relevance=0.85, recall=0.8)

    with TestClient(app2) as client2:
        listed = client2.get("/api/eval-runs", headers=headers)
        assert listed.status_code == 200
        assert [r["id"] for r in listed.json()] == [run_id]

        fetched = client2.get(f"/api/eval-runs/{run_id}", headers=headers)
        assert fetched.status_code == 200
        run_body = fetched.json()
        assert run_body["metrics"]["avg_faithfulness"] == 0.9
        assert len(run_body["case_results"]) == 1
        assert run_body["case_results"][0]["retrieval"]["mrr"] == 1.0
        assert run_body["case_results"][0]["judge"]["faithfulness"]["score"] == 0.9

        results_resp = client2.get(f"/api/eval-runs/{run_id}/results", headers=headers)
        assert results_resp.status_code == 200
        assert results_resp.json()[0]["case_id"] == "case_rrf_persist"

        # Post-hoc re-judging updates persisted scores in SQLite across another restart.
        rejudge = client2.post(f"/api/eval-runs/{run_id}/judge", headers=headers)
        assert rejudge.status_code == 200
        assert rejudge.json()["metrics"]["avg_faithfulness"] == 0.75

    app3 = create_authed_app(db_path=str(db_file))
    with TestClient(app3) as client3:
        reloaded = client3.get(f"/api/eval-runs/{run_id}", headers=headers)
        assert reloaded.status_code == 200
        assert reloaded.json()["metrics"]["avg_faithfulness"] == 0.75
        assert reloaded.json()["case_results"][0]["scores"]["faithfulness"] == 0.75

        # Deleting the run cascades to eval_case_results and eval_case_scores.
        assert client3.delete(f"/api/eval-runs/{run_id}", headers=headers).status_code == 204
        assert client3.get(f"/api/eval-runs/{run_id}", headers=headers).status_code == 404

    with sqlite3.connect(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM eval_case_results").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM eval_case_scores").fetchone() == (0,)


def _record_synthetic_run(
    store: EvalRunStore,
    *,
    scope_key: str,
    created_by: str,
    name: str,
    dataset_id: str,
    corpus_id: str,
    model: str,
    cases: list[EvalCaseResult],
) -> str:
    run = store.create(
        name=name,
        corpus_id=corpus_id,
        dataset_id=dataset_id,
        model=model,
        provider="openrouter",
        scope_key=scope_key,
        created_by=created_by,
        config=EvalRunConfig(top_k=5),
        total_cases=len(cases),
    )
    store.mark_running(run.id, total_cases=len(cases), scope_key=scope_key)
    metrics = compute_run_metrics(cases)
    store.finalize_run(
        run.id,
        status=EvalRunStatus.COMPLETED,
        metrics=metrics,
        case_results=cases,
    )
    return run.id


def test_historical_regression_tracking_endpoints_and_scoping(tmp_path: Path) -> None:
    """History endpoints track run trends, per-question score deltas, and tenant scoping."""
    db_file = str(tmp_path / "regression.db")
    app = create_authed_app(db_path=db_file)
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")

    store: EvalRunStore = app.state.eval_run_store

    def _case(
        case_id: str,
        *,
        mrr: float,
        faithfulness: float,
        latency_ms: float,
        status: EvalCaseStatus = EvalCaseStatus.COMPLETED,
    ) -> EvalCaseResult:
        scores = (
            {"mrr": mrr, "recall_at_k": mrr, "faithfulness": faithfulness}
            if status == EvalCaseStatus.COMPLETED
            else {}
        )
        return EvalCaseResult(
            case_id=case_id,
            question=f"Question for {case_id}?",
            expected_answer=f"Expected for {case_id}.",
            generated_answer=f"Answer for {case_id} [1]." if status == "completed" else "",
            status=status,
            latency_ms=latency_ms,
            retrieval_latency_ms=10.0,
            generation_latency_ms=max(0.0, latency_ms - 10.0),
            prompt_tokens=50,
            completion_tokens=20,
            total_tokens=70,
            cost_usd=0.001,
            scores=scores,
        )

    # Run 1: Baseline
    r1_id = _record_synthetic_run(
        store,
        scope_key="user:user_alice",
        created_by="user_alice",
        name="Run 1 Baseline",
        dataset_id="ds_reg",
        corpus_id="corp_1",
        model="openai/gpt-4o-mini",
        cases=[
            _case("c_1", mrr=1.0, faithfulness=0.9, latency_ms=100.0),
            _case("c_2", mrr=1.0, faithfulness=0.8, latency_ms=120.0),
        ],
    )
    # Run 2: Regression on c_1 and slower latency overall
    r2_id = _record_synthetic_run(
        store,
        scope_key="user:user_alice",
        created_by="user_alice",
        name="Run 2 Regressed",
        dataset_id="ds_reg",
        corpus_id="corp_1",
        model="openai/gpt-4o-mini",
        cases=[
            _case("c_1", mrr=0.5, faithfulness=0.4, latency_ms=260.0),
            _case("c_2", mrr=1.0, faithfulness=0.8, latency_ms=220.0),
        ],
    )
    # Run 3: Recovery / improvement over Run 2
    r3_id = _record_synthetic_run(
        store,
        scope_key="user:user_alice",
        created_by="user_alice",
        name="Run 3 Recovered",
        dataset_id="ds_reg",
        corpus_id="corp_1",
        model="openai/gpt-4o-mini",
        cases=[
            _case("c_1", mrr=1.0, faithfulness=0.95, latency_ms=90.0),
            _case("c_2", mrr=1.0, faithfulness=0.85, latency_ms=110.0),
        ],
    )

    with TestClient(app) as client:
        # Full run history (3 points, chronological order)
        hist_resp = client.get(
            "/api/eval-runs/history?dataset_id=ds_reg&model=openai/gpt-4o-mini",
            headers=alice_headers,
        )
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["total_runs"] == 3
        assert [pt["run_id"] for pt in hist["runs"]] == [r1_id, r2_id, r3_id]
        assert hist["previous_run_id"] == r2_id
        assert hist["latest_run_id"] == r3_id
        assert hist["improved_cases_count"] == 2
        assert hist["regressed_cases_count"] == 0

        # Run 2 regressed in both quality and latency compared to Run 1
        p2 = hist["runs"][1]
        assert p2["metric_deltas"]["avg_faithfulness"] == -0.25
        assert "avg_faithfulness" in p2["regressed_metrics"]
        assert "mrr" in p2["regressed_metrics"]
        assert "avg_latency_ms" in p2["regressed_metrics"]

        # Run 3 improved compared to Run 2
        p3 = hist["runs"][2]
        assert "avg_faithfulness" in p3["improved_metrics"]
        assert "avg_latency_ms" in p3["improved_metrics"]
        assert p3["regressed_metrics"] == []

        # Limit=2 returns the latest 2 runs in chronological order and reports regression vs r1
        hist_limit2 = client.get(
            "/api/eval-runs/history?dataset_id=ds_reg&limit=2",
            headers=alice_headers,
        ).json()
        assert [pt["run_id"] for pt in hist_limit2["runs"]] == [r2_id, r3_id]

        # Per-question score history for c_1
        case_hist_resp = client.get(
            "/api/eval-runs/cases/c_1/history?dataset_id=ds_reg",
            headers=alice_headers,
        )
        assert case_hist_resp.status_code == 200
        case_hist = case_hist_resp.json()
        assert case_hist["case_id"] == "c_1"
        assert case_hist["question"] == "Question for c_1?"
        assert case_hist["total_entries"] == 3
        e1, e2, e3 = case_hist["entries"]
        assert e1["run_id"] == r1_id
        assert e1["score_deltas"] == {}
        assert e2["run_id"] == r2_id
        assert e2["score_deltas"]["faithfulness"] == -0.5
        assert "faithfulness" in e2["regressed_metrics"]
        assert "mrr" in e2["regressed_metrics"]
        assert e3["run_id"] == r3_id
        assert e3["score_deltas"]["faithfulness"] == 0.55
        assert "faithfulness" in e3["improved_metrics"]

        # Optional metric filter narrows scores dictionary cleanly
        metric_filtered = client.get(
            "/api/eval-runs/cases/c_1/history?metric=faithfulness",
            headers=alice_headers,
        ).json()
        assert all(
            list(entry["scores"].keys()) == ["faithfulness"]
            for entry in metric_filtered["entries"]
        )

        # Tenant isolation: Bob sees no history for Alice's runs or cases
        bob_hist = client.get(
            "/api/eval-runs/history?dataset_id=ds_reg", headers=bob_headers
        ).json()
        assert bob_hist["total_runs"] == 0
        bob_case = client.get("/api/eval-runs/cases/c_1/history", headers=bob_headers).json()
        assert bob_case["total_entries"] == 0


def test_eval_run_store_mark_running_replaces_prior_case_rows(tmp_path: Path) -> None:
    """Re-triggering an existing run clears old persisted case results and scores."""
    store = EvalRunStore(db_path=str(tmp_path / "retrigger.db"))
    try:
        run = store.create(
            name="Retriggerable",
            corpus_id="c",
            dataset_id="ds",
            model="openai/gpt-4o-mini",
            scope_key="user:u1",
            created_by="u1",
            total_cases=1,
        )
        store.mark_running(run.id, total_cases=1, scope_key="user:u1")
        store.finalize_run(
            run.id,
            status=EvalRunStatus.COMPLETED,
            metrics={"mrr": 0.5},
            case_results=[
                EvalCaseResult(
                    case_id="case_old",
                    question="Old?",
                    expected_answer="Old.",
                    status=EvalCaseStatus.COMPLETED,
                    scores={"mrr": 0.5},
                )
            ],
        )
        assert len(store.get(run.id, scope_key="user:u1").case_results) == 1  # type: ignore[union-attr]

        restarted = store.mark_running(run.id, total_cases=1, scope_key="user:u1")
        assert restarted is not None
        assert restarted.status == EvalRunStatus.RUNNING
        assert restarted.case_results == []
        assert restarted.metrics == {}
        assert store.get_case_history("case_old", scope_key="user:u1").total_entries == 0
    finally:
        store.close()
