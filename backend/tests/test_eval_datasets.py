"""Unit and API tests for golden eval dataset schema, file import, CRUD, and tenant scoping."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.models.eval_dataset import EvalDatasetCreateRequest, GoldenEvalCaseInput
from app.services.eval_datasets import (
    EvalDatasetParseError,
    UnsupportedDatasetFormatError,
    parse_eval_dataset_bytes,
)
from tests.auth_helpers import auth_headers, create_authed_app


def test_golden_eval_case_normalizes_fields_and_rejects_blank_or_duplicate_ids() -> None:
    """GoldenEvalCaseInput trims fields, deduplicates chunk IDs/tags, and rejects bad data."""
    req = EvalDatasetCreateRequest(
        id="  golden_v1  ",
        name="  RAG Retrieval Golden Set  ",
        description="  Core citation checks  ",
        corpus_id="  research  ",
        cases=[
            GoldenEvalCaseInput(
                id="  q1 ",
                question="  What is RRF? ",
                expected_answer="  Reciprocal Rank Fusion merges ranked lists. ",
                expected_source_chunk_ids=[" chk_1 ", "chk_2", "chk_1", "  "],
                tags=[" fusion ", "retrieval", "fusion"],
                notes="  Baseline question  ",
            )
        ],
    )
    assert req.id == "golden_v1"
    assert req.name == "RAG Retrieval Golden Set"
    assert req.description == "Core citation checks"
    assert req.corpus_id == "research"
    assert req.cases[0].id == "q1"
    assert req.cases[0].expected_source_chunk_ids == ["chk_1", "chk_2"]
    assert req.cases[0].tags == ["fusion", "retrieval"]
    assert req.cases[0].notes == "Baseline question"

    with pytest.raises(ValidationError):
        GoldenEvalCaseInput(question="   ", expected_answer="Valid answer")

    with pytest.raises(ValidationError):
        GoldenEvalCaseInput(question="Valid question", expected_answer="   ")

    with pytest.raises(ValidationError):
        EvalDatasetCreateRequest(
            name="Bad IDs",
            cases=[
                GoldenEvalCaseInput(id="dup", question="Q1", expected_answer="A1"),
                GoldenEvalCaseInput(id="dup", question="Q2", expected_answer="A2"),
            ],
        )


def test_parse_eval_dataset_bytes_supports_json_jsonl_and_csv() -> None:
    """Dataset importer parses JSON objects/arrays, JSONL, and CSV with chunk IDs."""
    json_payload = json.dumps(
        {
            "name": "Smoke Suite",
            "corpus_id": "docs-main",
            "cases": [
                {
                    "question": "How does chunking work?",
                    "expected_answer": "Overlapping semantic chunks preserve context.",
                    "expected_source_chunk_ids": ["chunk_a", "chunk_b"],
                    "tags": ["ingestion"],
                }
            ],
        }
    ).encode("utf-8")
    parsed_json = parse_eval_dataset_bytes(json_payload, filename="smoke.json")
    assert parsed_json.name == "Smoke Suite"
    assert parsed_json.corpus_id == "docs-main"
    assert len(parsed_json.cases) == 1
    assert parsed_json.cases[0].expected_source_chunk_ids == ["chunk_a", "chunk_b"]

    jsonl_payload = (
        b'{"question":"Q1","expected_answer":"A1","expected_source_chunk_ids":["c1"]}\n'
        b'{"question":"Q2","expected_answer":"A2","expected_source_chunk_ids":["c2","c3"]}\n'
    )
    parsed_jsonl = parse_eval_dataset_bytes(
        jsonl_payload,
        filename="bench.jsonl",
        corpus_id_override="eval-corpus",
    )
    assert parsed_jsonl.name == "bench"
    assert parsed_jsonl.corpus_id == "eval-corpus"
    assert len(parsed_jsonl.cases) == 2
    assert parsed_jsonl.cases[1].expected_source_chunk_ids == ["c2", "c3"]

    csv_payload = (
        b"id,question,expected_answer,expected_source_chunk_ids,tags,notes\n"
        b'c_1,"What is BM25?","Lexical ranking.","chunk_10;chunk_11","lexical|bm25","Core"\n'
        b'c_2,"What is MRR?","Mean Reciprocal Rank.","[""chunk_12""]",retrieval,\n'
    )
    parsed_csv = parse_eval_dataset_bytes(
        csv_payload,
        filename="golden.csv",
        name_override="CSV Golden",
    )
    assert parsed_csv.name == "CSV Golden"
    assert len(parsed_csv.cases) == 2
    assert parsed_csv.cases[0].expected_source_chunk_ids == ["chunk_10", "chunk_11"]
    assert parsed_csv.cases[0].tags == ["lexical", "bm25"]
    assert parsed_csv.cases[1].expected_source_chunk_ids == ["chunk_12"]


def test_parse_eval_dataset_bytes_rejects_invalid_inputs() -> None:
    """Dataset importer rejects unsupported formats, empty payloads, and bad schemas."""
    with pytest.raises(UnsupportedDatasetFormatError):
        parse_eval_dataset_bytes(b"hello", filename="notes.txt")

    with pytest.raises(EvalDatasetParseError):
        parse_eval_dataset_bytes(b"   ", filename="empty.json")

    with pytest.raises(EvalDatasetParseError):
        parse_eval_dataset_bytes(b'{"cases": []}', filename="empty_cases.json")

    with pytest.raises(EvalDatasetParseError):
        parse_eval_dataset_bytes(b"question\nonly question", filename="bad.csv")


def test_eval_datasets_crud_import_and_tenant_scoping() -> None:
    """API supports create, import, list, get, update, delete, and strict user/org isolation."""
    client = TestClient(create_authed_app())
    alice_headers = auth_headers(user_id="user_alice")
    acme_alice_headers = auth_headers(user_id="user_alice", org_id="org_acme")
    acme_carol_headers = auth_headers(user_id="user_carol", org_id="org_acme")

    create_resp = client.post(
        "/api/eval-datasets",
        headers=alice_headers,
        json={
            "id": "golden_rag_v1",
            "name": "Golden RAG v1",
            "description": "Initial golden set",
            "corpus_id": "default",
            "cases": [
                {
                    "question": "How is RRF computed?",
                    "expected_answer": "By summing 1 / (k + rank) across retrievers.",
                    "expected_source_chunk_ids": ["doc1_chk_0"],
                    "tags": ["hybrid-search"],
                }
            ],
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["id"] == "golden_rag_v1"
    assert created["case_count"] == 1
    assert created["scope_key"] == "user:user_alice"
    assert created["cases"][0]["id"].startswith("case_")

    # Duplicate explicit ID in same scope returns 409 Conflict.
    dup_resp = client.post(
        "/api/eval-datasets",
        headers=alice_headers,
        json={"id": "golden_rag_v1", "name": "Duplicate", "cases": []},
    )
    assert dup_resp.status_code == 409

    # Same explicit ID in org scope is allowed and completely isolated.
    org_import_resp = client.post(
        "/api/eval-datasets/import",
        headers=acme_alice_headers,
        files={
            "file": (
                "acme_golden.json",
                json.dumps(
                    {
                        "id": "golden_rag_v1",
                        "name": "Acme Golden Suite",
                        "corpus_id": "prod-docs",
                        "cases": [
                            {
                                "id": "case_acme_1",
                                "question": "What SLA applies?",
                                "expected_answer": "99.9% uptime SLA.",
                                "expected_source_chunk_ids": ["acme_chk_1", "acme_chk_2"],
                            }
                        ],
                    }
                ).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert org_import_resp.status_code == 201
    org_ds = org_import_resp.json()
    assert org_ds["scope_key"] == "org:org_acme"
    assert org_ds["org_id"] == "org_acme"
    assert org_ds["case_count"] == 1

    # Alice personal vs Acme org isolation.
    alice_list = client.get("/api/eval-datasets", headers=alice_headers).json()
    assert [item["id"] for item in alice_list] == ["golden_rag_v1"]
    assert alice_list[0]["name"] == "Golden RAG v1"

    carol_list = client.get(
        "/api/eval-datasets",
        headers=acme_carol_headers,
        params={"corpus_id": "prod-docs"},
    ).json()
    assert len(carol_list) == 1
    assert carol_list[0]["name"] == "Acme Golden Suite"

    # Update Alice's dataset with a second test case.
    update_resp = client.put(
        "/api/eval-datasets/golden_rag_v1",
        headers=alice_headers,
        json={
            "name": "Golden RAG v1.1",
            "cases": [
                {
                    "id": created["cases"][0]["id"],
                    "question": "How is RRF computed?",
                    "expected_answer": "By summing 1 / (k + rank) across retrievers.",
                    "expected_source_chunk_ids": ["doc1_chk_0"],
                },
                {
                    "question": "What does reranking do?",
                    "expected_answer": "Rescores fused candidates by semantic interaction.",
                    "expected_source_chunk_ids": ["doc1_chk_1", "doc1_chk_2"],
                },
            ],
        },
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    assert updated["name"] == "Golden RAG v1.1"
    assert updated["case_count"] == 2

    # Same-org teammate Carol can get/delete Acme's dataset; Alice's personal scope cannot.
    assert (
        client.get("/api/eval-datasets/golden_rag_v1", headers=acme_carol_headers).json()["name"]
        == "Acme Golden Suite"
    )
    assert (
        client.delete("/api/eval-datasets/golden_rag_v1", headers=acme_carol_headers).status_code
        == 204
    )
    assert (
        client.get("/api/eval-datasets/golden_rag_v1", headers=acme_alice_headers).status_code
        == 404
    )
    assert (
        client.get("/api/eval-datasets/golden_rag_v1", headers=alice_headers).status_code == 200
    )
