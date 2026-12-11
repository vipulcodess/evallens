"""API tests for the citation-grounded SSE POST /api/query endpoint."""

import json
from collections.abc import AsyncIterator, Sequence

import httpx
from fastapi.testclient import TestClient

from app.services.embeddings import EmbeddingError
from app.services.hybrid_search import HybridSearchService
from app.services.llm import ChatMessage, LLMError, LLMStreamChunk, OpenRouterLLMProvider
from app.services.query import QueryService
from tests.auth_helpers import auth_headers, create_authed_app


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, object]]]:
    """Parse raw SSE text into ordered (event_name, json_data) tuples."""
    events: list[tuple[str, dict[str, object]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class _FailingEmbedder:
    @property
    def dimensions(self) -> int:
        return 8

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("embedding service unreachable")

    async def embed_query(self, query: str) -> list[float]:
        raise EmbeddingError("embedding service unreachable")


class _FailingLLMProvider:
    @property
    def provider_name(self) -> str:
        return "failing"

    @property
    def model_name(self) -> str:
        return "failing-model"

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = (messages, model, temperature, max_tokens)
        yield LLMStreamChunk(delta="Partial answer ")
        raise LLMError("upstream token stream interrupted")


def test_query_sse_streams_grounded_answer_with_inline_citations() -> None:
    """POST /api/query streams sources, token deltas, resolved [1]/[2] citations, and done."""
    client = TestClient(create_authed_app())
    headers = auth_headers()

    doc_rag = (
        b"# Hybrid Search\n"
        b"Reciprocal Rank Fusion combines dense vector similarity and BM25 lexical scoring.\n\n"
        b"# Grounded Citations\n"
        b"Citation spans map inline bracket references back to exact source chunk offsets.\n"
    )
    doc_other = (
        b"# Unrelated Notes\n"
        b"PostgreSQL vacuum tuning optimizes tuple visibility in busy OLTP tables.\n"
    )

    ingest_rag = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("rag_guide.md", doc_rag, "text/markdown")},
        data={"corpus_id": "eval-corpus", "chunk_size": "130", "chunk_overlap": "15"},
    )
    assert ingest_rag.status_code == 201
    rag_doc_id = ingest_rag.json()["id"]

    ingest_other = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("postgres.md", doc_other, "text/markdown")},
        data={"corpus_id": "ops-corpus", "chunk_size": "130", "chunk_overlap": "15"},
    )
    assert ingest_other.status_code == 201

    with client.stream(
        "POST",
        "/api/query",
        headers=headers,
        json={
            "query": "How do Reciprocal Rank Fusion and citation spans work?",
            "corpus_id": "eval-corpus",
            "top_k": 3,
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        raw_stream = response.read().decode("utf-8")

    events = _parse_sse_events(raw_stream)
    event_names = [name for name, _ in events]

    assert event_names[0] == "sources"
    assert "token" in event_names
    assert event_names[-2] == "citations"
    assert event_names[-1] == "done"

    sources_payload = events[0][1]
    sources = sources_payload["sources"]
    assert isinstance(sources, list)
    assert len(sources) >= 2
    assert all(src["document_id"] == rag_doc_id for src in sources)
    assert [src["citation_index"] for src in sources] == list(range(1, len(sources) + 1))

    streamed_answer = "".join(
        str(payload["delta"]) for name, payload in events if name == "token"
    )
    citations_payload = events[-2][1]
    assert citations_payload["answer"] == streamed_answer
    assert citations_payload["invalid_indices"] == []

    cited_indices = citations_payload["cited_indices"]
    assert isinstance(cited_indices, list)
    assert 1 in cited_indices
    assert 2 in cited_indices

    spans = citations_payload["citations"]
    assert isinstance(spans, list)
    assert len(spans) >= 2
    source_by_idx = {src["citation_index"]: src for src in sources}
    for span in spans:
        idx = span["citation_index"]
        assert span["chunk_id"] == source_by_idx[idx]["chunk_id"]
        assert span["document_id"] == rag_doc_id
        assert streamed_answer[span["start_char"] : span["end_char"]] == span["marker"]

    done_payload = events[-1][1]
    assert done_payload["provider"] == "local"
    usage = done_payload["usage"]
    assert isinstance(usage, dict)
    assert usage["total_tokens"] > 0
    assert usage["latency_ms"] >= 0.0


def test_query_sse_with_empty_corpus_emits_no_fabricated_citations() -> None:
    """Querying an empty corpus returns zero sources and zero citations cleanly."""
    client = TestClient(create_authed_app())
    headers = auth_headers()

    response = client.post(
        "/api/query",
        headers=headers,
        json={"query": "What is inside the empty corpus?", "corpus_id": "missing"},
    )
    assert response.status_code == 200
    events = _parse_sse_events(response.text)

    assert [name for name, _ in events] == ["sources", "token", "citations", "done"]
    assert events[0][1]["sources"] == []
    assert events[2][1]["citations"] == []
    assert events[2][1]["cited_indices"] == []


def test_query_sse_with_openrouter_provider_and_model_override() -> None:
    """POST /api/query forwards OpenRouter SSE deltas and resolves inline [1], [2] spans."""
    app = create_authed_app()
    client = TestClient(app)
    headers = auth_headers()

    client.post(
        "/api/documents/ingest",
        headers=headers,
        files={
            "file": (
                "evals.md",
                (
                    b"# Faithfulness\n"
                    b"Faithfulness measures whether claims match retrieved context.\n\n"
                    b"# Recall\nContext recall checks if expected chunks were retrieved.\n"
                ),
                "text/markdown",
            )
        },
        data={"corpus_id": "metrics", "chunk_size": "110", "chunk_overlap": "10"},
    )

    def mock_openrouter(request: httpx.Request) -> httpx.Response:
        req_json = json.loads(request.content.decode("utf-8"))
        assert req_json["model"] == "openai/gpt-4o"
        sse_data = (
            'data: {"choices":[{"delta":{"content":"Faithfulness checks grounding [1] "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"and recall checks coverage [2]."}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":80,'
            '"completion_tokens":14,"total_tokens":94}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(status_code=200, content=sse_data.encode("utf-8"))

    or_provider = OpenRouterLLMProvider(
        api_key="sk-or-test",
        model="openai/gpt-4o-mini",
        transport=httpx.MockTransport(mock_openrouter),
    )
    app.state.llm_provider = or_provider
    app.state.query_service = QueryService(
        search_service=app.state.hybrid_search_service,
        llm_provider=or_provider,
    )

    response = client.post(
        "/api/query",
        headers=headers,
        json={
            "query": "What do faithfulness and recall measure?",
            "corpus_id": "metrics",
            "model": "openai/gpt-4o",
        },
    )
    assert response.status_code == 200
    events = _parse_sse_events(response.text)

    assert events[0][0] == "sources"
    assert events[-2][0] == "citations"
    assert events[-2][1]["cited_indices"] == [1, 2]
    assert events[-1][0] == "done"
    assert events[-1][1]["provider"] == "openrouter"
    assert events[-1][1]["model"] == "openai/gpt-4o"
    assert events[-1][1]["usage"]["total_tokens"] == 94


def test_query_sse_validation_and_error_handling() -> None:
    """Validation errors return 422, retrieval failures return 502, LLM errors emit SSE error."""
    app = create_authed_app()
    client = TestClient(app)
    headers = auth_headers()

    assert client.post("/api/query", headers=headers, json={"query": "   "}).status_code == 422
    assert (
        client.post(
            "/api/query",
            headers=headers,
            json={"query": "valid", "dense_weight": 0.0, "bm25_weight": 0.0},
        ).status_code
        == 422
    )

    client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("doc.txt", b"EvalLens citation grounding test chunk.", "text/plain")},
    )

    # Mid-stream LLM failure emits an SSE `error` event cleanly.
    app.state.query_service = QueryService(
        search_service=app.state.hybrid_search_service,
        llm_provider=_FailingLLMProvider(),
    )
    err_resp = client.post("/api/query", headers=headers, json={"query": "citation grounding"})
    assert err_resp.status_code == 200
    err_events = _parse_sse_events(err_resp.text)
    assert err_events[0][0] == "sources"
    assert err_events[1][0] == "token"
    assert err_events[-1][0] == "error"
    assert err_events[-1][1]["code"] == "llm_error"
    assert "upstream token stream interrupted" in str(err_events[-1][1]["message"])

    # Pre-stream retrieval failure returns HTTP 502.
    failing_search = HybridSearchService(
        store=app.state.document_store,
        embedder=_FailingEmbedder(),
    )
    app.state.hybrid_search_service = failing_search
    app.state.query_service = QueryService(
        search_service=failing_search,
        llm_provider=app.state.llm_provider,
    )
    failed_retrieval = client.post(
        "/api/query",
        headers=headers,
        json={"query": "citation grounding"},
    )
    assert failed_retrieval.status_code == 502
    assert "embedding service unreachable" in failed_retrieval.json()["detail"]
