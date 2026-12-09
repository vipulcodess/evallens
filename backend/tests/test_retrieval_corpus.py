"""Retrieval quality unit tests on a realistic multi-document sample corpus."""

from dataclasses import dataclass

from app.services.chunking import ChunkingConfig
from app.services.embeddings import LocalDenseEmbeddingProvider
from app.services.hybrid_search import HybridSearchService
from app.services.ingestion import IngestionService
from app.services.reranker import LocalRerankerProvider
from app.services.store import DocumentStore


@dataclass(frozen=True)
class _CorpusQueryCase:
    query: str
    expected_substring: str
    corpus_id: str | None = "evallens-docs"
    top_k: int = 3


_SAMPLE_DOCUMENTS: list[tuple[str, str, bytes]] = [
    (
        "retrieval_architecture.md",
        "evallens-docs",
        (
            b"---\n"
            b"title: EvalLens Retrieval Architecture\n"
            b"author: Platform Team\n"
            b"---\n\n"
            b"# Hybrid Search and Reciprocal Rank Fusion\n"
            b"EvalLens retrieves candidate chunks by combining dense cosine similarity "
            b"and Okapi BM25 lexical scoring. Reciprocal Rank Fusion merges ranked lists "
            b"using the smoothing constant k=60 so chunks appearing near the top of both "
            b"retrievers receive the strongest fused score.\n\n"
            b"# Cross-Encoder Reranking Stage\n"
            b"After initial candidate retrieval, a cross-interaction reranker scores "
            b"query-passage pairs jointly to inspect exact phrase match, term coverage, "
            b"and minimum-span proximity. This reranking layer trades modest compute "
            b"for higher precision at top ranks.\n\n"
            b"# Citation Provenance Streaming\n"
            b"The SSE query endpoint emits inline [1] and [2] citation markers tied to "
            b"character offsets char_start and char_end in each retrieved chunk.\n"
        ),
    ),
    (
        "evaluation_metrics.md",
        "evallens-docs",
        (
            b"# LLM-as-a-Judge Metrics\n"
            b"Faithfulness measures whether every factual claim in a generated answer is "
            b"grounded in the retrieved context chunks without unsupported hallucinations.\n\n"
            b"# Answer Relevance and Context Recall\n"
            b"Answer relevance evaluates how directly the response addresses the user "
            b"question. Context recall checks whether all ground-truth facts from the "
            b"reference answer appear in the retrieved evidence passages.\n\n"
            b"# Deterministic Retrieval Diagnostics\n"
            b"Alongside LLM judges, EvalLens computes deterministic Mean Reciprocal Rank "
            b"(MRR) and Recall@K against expected source chunk IDs.\n"
        ),
    ),
    (
        "openrouter_benchmarking.txt",
        "evallens-docs",
        (
            b"OpenRouter Multi-Model Benchmarking Guide.\n\n"
            b"When benchmarking frontier models, transient throttling errors return "
            b"HTTP 429 with error code ERR_OPENROUTER_429. Workers retry with jittered "
            b"exponential backoff up to three attempts.\n\n"
            b"Benchmark matrices compare model accuracy against p95 latency in milliseconds "
            b"and estimated USD cost per 1,000 queries.\n"
        ),
    ),
    (
        "infra_runbook.md",
        "infra-runbooks",
        (
            b"# Cloudflare D1 Database Migrations\n"
            b"Run wrangler d1 migrations apply before promoting a new Worker revision. "
            b"Keep p95 database query latency below 25 milliseconds in production.\n"
        ),
    ),
]


_CORPUS_QUERIES: list[_CorpusQueryCase] = [
    _CorpusQueryCase(
        query="Reciprocal Rank Fusion smoothing constant k=60",
        expected_substring="smoothing constant k=60",
    ),
    _CorpusQueryCase(
        query="cross-interaction reranker exact phrase minimum-span proximity",
        expected_substring="cross-interaction reranker scores",
    ),
    _CorpusQueryCase(
        query="Faithfulness grounded unsupported hallucinations",
        expected_substring="without unsupported hallucinations",
    ),
    _CorpusQueryCase(
        query="ERR_OPENROUTER_429 exponential backoff",
        expected_substring="ERR_OPENROUTER_429",
    ),
    _CorpusQueryCase(
        query="Mean Reciprocal Rank deterministic Recall@K",
        expected_substring="Mean Reciprocal Rank (MRR)",
    ),
    _CorpusQueryCase(
        query="inline citation markers char_start char_end",
        expected_substring="char_start and char_end",
    ),
    _CorpusQueryCase(
        query="p95 latency USD cost per 1000 queries",
        expected_substring="estimated USD cost per 1,000 queries",
    ),
]


def _build_sample_corpus_service() -> tuple[DocumentStore, HybridSearchService]:
    store = DocumentStore()
    ingestion = IngestionService(store=store)
    chunk_config = ChunkingConfig(chunk_size=340, chunk_overlap=50)
    for filename, corpus_id, content in _SAMPLE_DOCUMENTS:
        ingestion.ingest_bytes(
            raw_bytes=content,
            filename=filename,
            corpus_id=corpus_id,
            chunk_config=chunk_config,
        )

    service = HybridSearchService(
        store=store,
        embedder=LocalDenseEmbeddingProvider(dimensions=256),
        reranker=LocalRerankerProvider(),
        default_rrf_k=60,
    )
    return store, service


async def test_sample_corpus_retrieval_accuracy_and_mrr() -> None:
    """Hybrid search + reranking achieves strong Hit@1, Hit@3, and MRR on sample corpus."""
    store, service = _build_sample_corpus_service()
    assert len(store.get_chunks(corpus_id="evallens-docs")) >= 7
    assert len(store.get_chunks(corpus_id="infra-runbooks")) >= 1

    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks: list[float] = []
    baseline_reciprocal_ranks: list[float] = []

    for case in _CORPUS_QUERIES:
        reranked_resp = await service.search(
            case.query,
            corpus_id=case.corpus_id,
            top_k=case.top_k,
            candidate_k=12,
            rerank=True,
        )
        assert reranked_resp.reranked is True
        assert all(hit.document_id != "" for hit in reranked_resp.results)

        found_rank = next(
            (
                hit.rank
                for hit in reranked_resp.results
                if case.expected_substring in hit.content
            ),
            None,
        )
        assert found_rank is not None, f"Missing expected chunk for query: {case.query}"
        if found_rank == 1:
            hits_at_1 += 1
        if found_rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1.0 / found_rank)

        baseline_resp = await service.search(
            case.query,
            corpus_id=case.corpus_id,
            top_k=case.top_k,
            candidate_k=12,
            rerank=False,
        )
        baseline_rank = next(
            (
                hit.rank
                for hit in baseline_resp.results
                if case.expected_substring in hit.content
            ),
            None,
        )
        baseline_reciprocal_ranks.append((1.0 / baseline_rank) if baseline_rank else 0.0)

    total = len(_CORPUS_QUERIES)
    mrr = sum(reciprocal_ranks) / total
    baseline_mrr = sum(baseline_reciprocal_ranks) / total

    assert hits_at_3 == total
    assert hits_at_1 >= total - 1
    assert mrr >= 0.90
    assert mrr >= baseline_mrr


async def test_sample_corpus_isolation_and_candidate_pool_expansion() -> None:
    """Corpus filtering isolates documents and candidate_k feeds reranking pool."""
    store, service = _build_sample_corpus_service()

    docs_only = await service.search(
        "wrangler d1 migrations latency",
        corpus_id="evallens-docs",
        top_k=3,
    )
    assert all("wrangler d1" not in hit.content.lower() for hit in docs_only.results)

    runbooks_only = await service.search(
        "wrangler d1 migrations latency",
        corpus_id="infra-runbooks",
        top_k=2,
    )
    assert len(runbooks_only.results) == 1
    assert "wrangler d1 migrations apply" in runbooks_only.results[0].content

    # Global search across all corpora with top_k=1 and candidate_k=10 still surfaces D1 doc.
    global_top = await service.search(
        "wrangler d1 migrations apply",
        corpus_id=None,
        top_k=1,
        candidate_k=10,
        rerank_top_n=10,
    )
    assert len(global_top.results) == 1
    assert "wrangler d1 migrations apply" in global_top.results[0].content
    assert len(store.list_documents()) == 4
