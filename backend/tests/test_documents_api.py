"""API tests for document ingestion, listing, retrieval, and deletion endpoints."""

from fastapi.testclient import TestClient

from tests.auth_helpers import auth_headers, create_authed_app
from tests.test_ingestion import build_test_pdf


def test_ingest_markdown_list_get_and_delete() -> None:
    """Full lifecycle: POST /ingest -> GET list -> GET detail -> DELETE."""
    client = TestClient(create_authed_app())
    headers = auth_headers()
    md_bytes = (
        b"---\n"
        b"title: Chunking Guide\n"
        b"author: EvalLens Team\n"
        b"---\n\n"
        b"# Introduction\n"
        b"First sentence explains semantic boundaries. Second sentence explains overlap.\n\n"
        b"# Details\n"
        b"Third sentence adds provenance metadata for citations.\n"
    )

    ingest_resp = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("guide.md", md_bytes, "text/markdown")},
        data={"corpus_id": "rag-docs", "chunk_size": "140", "chunk_overlap": "40"},
    )
    assert ingest_resp.status_code == 201
    payload = ingest_resp.json()
    doc_id = payload["id"]
    assert payload["corpus_id"] == "rag-docs"
    assert payload["scope_key"] == "user:user_test_1"
    assert payload["chunk_count"] >= 2
    assert payload["metadata"]["format"] == "markdown"
    assert payload["metadata"]["title"] == "Chunking Guide"
    assert payload["metadata"]["author"] == "EvalLens Team"
    assert payload["metadata"]["headings"] == ["Introduction", "Details"]

    list_resp = client.get("/api/documents", headers=headers, params={"corpus_id": "rag-docs"})
    assert list_resp.status_code == 200
    summaries = list_resp.json()
    assert len(summaries) == 1
    assert summaries[0]["id"] == doc_id

    other_list = client.get("/api/documents", headers=headers, params={"corpus_id": "other"})
    assert other_list.status_code == 200
    assert other_list.json() == []

    detail_resp = client.get(f"/api/documents/{doc_id}", headers=headers)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == doc_id
    assert "First sentence explains semantic boundaries." in detail["raw_text"]
    assert len(detail["chunks"]) == payload["chunk_count"]

    delete_resp = client.delete(f"/api/documents/{doc_id}", headers=headers)
    assert delete_resp.status_code == 204

    missing_resp = client.get(f"/api/documents/{doc_id}", headers=headers)
    assert missing_resp.status_code == 404


def test_ingest_pdf_returns_page_metadata() -> None:
    """POST /api/documents/ingest extracts PDF page numbers and metadata."""
    client = TestClient(create_authed_app())
    headers = auth_headers()
    pdf_bytes = build_test_pdf(
        pages=[
            "Page one states the latency budget for production retrieval pipelines.",
            "Page two defines faithfulness scoring and groundedness evaluation.",
        ],
        title="Benchmark Spec",
        author="Bob",
    )

    resp = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("spec.pdf", pdf_bytes, "application/pdf")},
        data={"chunk_size": "80", "chunk_overlap": "10"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["metadata"]["format"] == "pdf"
    assert data["metadata"]["page_count"] == 2
    assert data["metadata"]["title"] == "Benchmark Spec"
    assert data["metadata"]["author"] == "Bob"
    assert len(data["chunks"]) == 2
    assert data["chunks"][0]["metadata"]["page_number"] == 1
    assert data["chunks"][1]["metadata"]["page_number"] == 2


def test_ingest_error_responses() -> None:
    """Unsupported types, empty files, and invalid chunk configs return 4xx errors."""
    client = TestClient(create_authed_app())
    headers = auth_headers()

    bad_type = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("binary.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_type.status_code == 415

    empty_file = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400

    bad_chunk = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"chunk_size": "100", "chunk_overlap": "120"},
    )
    assert bad_chunk.status_code == 400
