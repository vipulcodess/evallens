"""Citation-grounded RAG query orchestration and SSE event formatting."""

import time
from collections.abc import AsyncIterator, Sequence

from pydantic import BaseModel

from app.models.query import (
    CitationsEvent,
    CitationSource,
    DoneEvent,
    ErrorEvent,
    QueryRequest,
    QueryUsage,
    SourcesEvent,
    TokenEvent,
)
from app.models.search import HybridSearchResponse
from app.services.citations import build_citation_prompt, extract_citations
from app.services.hybrid_search import HybridSearchService
from app.services.llm import LLMError, LLMProvider


def format_sse_event(event: str, payload: BaseModel) -> str:
    """Serialize a Pydantic event payload into a standard SSE frame."""
    return f"event: {event}\ndata: {payload.model_dump_json()}\n\n"


def build_citation_sources(search_response: HybridSearchResponse) -> list[CitationSource]:
    """Map ranked SearchHit items to 1-based [1], [2] CitationSource entries."""
    sources: list[CitationSource] = []
    for idx, hit in enumerate(search_response.results, start=1):
        sources.append(
            CitationSource(
                citation_index=idx,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.metadata.filename,
                content=hit.content,
                char_start=hit.metadata.char_start,
                char_end=hit.metadata.char_end,
                page_number=hit.metadata.page_number,
                section_heading=hit.metadata.section_heading,
                rrf_score=hit.rrf_score,
                rerank_score=hit.rerank_score,
                dense_score=hit.dense_score,
                bm25_score=hit.bm25_score,
            )
        )
    return sources


class QueryService:
    """Coordinates hybrid retrieval, grounded LLM streaming, and citation provenance."""

    def __init__(
        self,
        search_service: HybridSearchService,
        llm_provider: LLMProvider,
        *,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
    ) -> None:
        self._search_service = search_service
        self._llm = llm_provider
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

    async def retrieve_sources(
        self,
        request: QueryRequest,
        *,
        scope_key: str | None = None,
    ) -> tuple[HybridSearchResponse, list[CitationSource]]:
        """Run hybrid retrieval + reranking and assign 1-based citation indices."""
        search_response = await self._search_service.search(
            request.query,
            scope_key=scope_key,
            corpus_id=request.corpus_id,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rrf_k=request.rrf_k,
            dense_weight=request.dense_weight,
            bm25_weight=request.bm25_weight,
            rerank=request.rerank,
            rerank_top_n=request.rerank_top_n,
        )
        return search_response, build_citation_sources(search_response)

    async def stream_sse(
        self,
        request: QueryRequest,
        search_response: HybridSearchResponse,
        sources: Sequence[CitationSource],
    ) -> AsyncIterator[str]:
        """Yield SSE frames (`sources`, `token`*, `citations`, `done` or `error`)."""
        started = time.perf_counter()
        resolved_model = request.model or self._llm.model_name
        resolved_temperature = (
            request.temperature
            if request.temperature is not None
            else self._default_temperature
        )
        resolved_max_tokens = (
            request.max_tokens if request.max_tokens is not None else self._default_max_tokens
        )

        yield format_sse_event(
            "sources",
            SourcesEvent(
                query=search_response.query,
                corpus_id=search_response.corpus_id,
                reranked=search_response.reranked,
                reranker_model=search_response.reranker_model,
                sources=list(sources),
            ),
        )

        if not sources:
            empty_answer = (
                "I could not find any relevant chunks in the indexed corpus to answer "
                "this question."
            )
            yield format_sse_event("token", TokenEvent(delta=empty_answer))
            yield format_sse_event(
                "citations",
                CitationsEvent(
                    answer=empty_answer,
                    citations=[],
                    cited_indices=[],
                    invalid_indices=[],
                ),
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            yield format_sse_event(
                "done",
                DoneEvent(
                    model=resolved_model,
                    provider=self._llm.provider_name,
                    usage=QueryUsage(latency_ms=elapsed_ms),
                ),
            )
            return

        messages = build_citation_prompt(search_response.query, sources)
        answer_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        try:
            async for chunk in self._llm.stream_chat(
                messages,
                model=request.model,
                temperature=resolved_temperature,
                max_tokens=resolved_max_tokens,
            ):
                if chunk.delta:
                    answer_parts.append(chunk.delta)
                    yield format_sse_event("token", TokenEvent(delta=chunk.delta))
                if chunk.prompt_tokens is not None:
                    prompt_tokens = chunk.prompt_tokens
                if chunk.completion_tokens is not None:
                    completion_tokens = chunk.completion_tokens
                if chunk.total_tokens is not None:
                    total_tokens = chunk.total_tokens
        except LLMError as exc:
            yield format_sse_event(
                "error",
                ErrorEvent(code="llm_error", message=str(exc)),
            )
            return

        full_answer = "".join(answer_parts)
        spans, cited_indices, invalid_indices = extract_citations(full_answer, sources)

        yield format_sse_event(
            "citations",
            CitationsEvent(
                answer=full_answer,
                citations=spans,
                cited_indices=cited_indices,
                invalid_indices=invalid_indices,
            ),
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        yield format_sse_event(
            "done",
            DoneEvent(
                model=resolved_model,
                provider=self._llm.provider_name,
                usage=QueryUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=elapsed_ms,
                ),
            ),
        )
