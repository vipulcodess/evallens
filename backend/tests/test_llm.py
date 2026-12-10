"""Unit tests for LocalGroundedLLMProvider and OpenRouterLLMProvider."""

import json

import httpx
import pytest

from app.config import Settings
from app.models.query import CitationSource
from app.services.citations import build_citation_prompt, extract_citations
from app.services.llm import (
    ChatMessage,
    LLMError,
    LocalGroundedLLMProvider,
    OpenRouterLLMProvider,
    build_llm_provider,
)


async def test_local_grounded_llm_streams_inline_citations() -> None:
    """LocalGroundedLLMProvider streams deltas with valid [1], [2] citations."""
    sources = [
        CitationSource(
            citation_index=1,
            chunk_id="c1",
            document_id="d1",
            filename="rag.md",
            content="Hybrid search fuses dense vector embeddings with BM25 lexical scoring.",
            char_start=0,
            char_end=71,
            rrf_score=0.03,
        ),
        CitationSource(
            citation_index=2,
            chunk_id="c2",
            document_id="d1",
            filename="rag.md",
            content="Reranking improves top-k precision before grounded answer synthesis.",
            char_start=72,
            char_end=140,
            rrf_score=0.025,
        ),
    ]
    messages = build_citation_prompt("How do hybrid search and reranking work?", sources)
    provider = LocalGroundedLLMProvider()

    deltas: list[str] = []
    usage_chunks = []
    async for chunk in provider.stream_chat(messages):
        if chunk.delta:
            deltas.append(chunk.delta)
        if chunk.total_tokens is not None:
            usage_chunks.append(chunk)

    full_answer = "".join(deltas)
    spans, cited_indices, invalid_indices = extract_citations(full_answer, sources)
    assert len(deltas) >= 3
    assert cited_indices == [1, 2]
    assert invalid_indices == []
    assert len(spans) == 2
    assert len(usage_chunks) == 1
    assert usage_chunks[0].total_tokens is not None and usage_chunks[0].total_tokens > 0


async def test_openrouter_llm_provider_streams_sse_and_captures_usage() -> None:
    """OpenRouterLLMProvider parses SSE deltas, model override, and usage metrics."""
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer test-or-key"
        captured_payload = json.loads(request.content.decode("utf-8"))

        sse_body = (
            ": openrouter keepalive\n\n"
            'data: {"choices":[{"delta":{"content":"RRF merges rankings "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"[1]."}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":42,'
            '"completion_tokens":8,"total_tokens":50}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    provider = OpenRouterLLMProvider(
        api_key="test-or-key",
        model="openai/gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )

    deltas: list[str] = []
    final_usage = None
    async for chunk in provider.stream_chat(
        [ChatMessage(role="user", content="Explain RRF")],
        model="anthropic/claude-3.5-sonnet",
        temperature=0.2,
        max_tokens=256,
    ):
        if chunk.delta:
            deltas.append(chunk.delta)
        if chunk.total_tokens is not None:
            final_usage = chunk

    assert captured_payload["model"] == "anthropic/claude-3.5-sonnet"
    assert captured_payload["stream"] is True
    assert "".join(deltas) == "RRF merges rankings [1]."
    assert final_usage is not None
    assert final_usage.prompt_tokens == 42
    assert final_usage.completion_tokens == 8
    assert final_usage.total_tokens == 50


async def test_openrouter_llm_provider_raises_on_http_and_stream_errors() -> None:
    """HTTP error status and in-stream error frames raise LLMError."""
    bad_http = OpenRouterLLMProvider(
        api_key="test-key",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(status_code=429, text="rate limit exceeded")
        ),
    )
    with pytest.raises(LLMError, match="HTTP 429"):
        async for _chunk in bad_http.stream_chat([ChatMessage(role="user", content="hi")]):
            pass

    stream_err = OpenRouterLLMProvider(
        api_key="test-key",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                status_code=200,
                content=b'data: {"error":{"message":"model overloaded"}}\n\n',
            )
        ),
    )
    with pytest.raises(LLMError, match="model overloaded"):
        async for _chunk in stream_err.stream_chat([ChatMessage(role="user", content="hi")]):
            pass


def test_build_llm_provider_respects_settings() -> None:
    """build_llm_provider selects local fallback or OpenRouter based on settings."""
    local_provider = build_llm_provider(Settings(llm_provider="auto", openrouter_api_key=""))
    assert local_provider.provider_name == "local"

    or_provider = build_llm_provider(
        Settings(llm_provider="auto", openrouter_api_key="sk-or-test")
    )
    assert or_provider.provider_name == "openrouter"

    with pytest.raises(ValueError, match="EVALLENS_OPENROUTER_API_KEY"):
        build_llm_provider(Settings(llm_provider="openrouter", openrouter_api_key=""))
