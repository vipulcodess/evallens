# EvalLens — Production RAG & LLM Benchmarking Studio

A citation-grounded document Q&A engine paired with an **automated LLM evaluation suite**. Upload documents, query them with inline source-chunk provenance, and benchmark multiple models via OpenRouter on accuracy, faithfulness, latency, and cost.

## Stack
- **Backend:** FastAPI, async ingestion, hybrid retrieval (vector + BM25), reranking, SSE streaming
- **Frontend:** Next.js (App Router), split-pane citation viewer, eval comparison dashboard
- **AI & Evals:** OpenRouter (multi-model benchmarking + LLM-as-a-judge)
- **Auth & Infra:** Clerk, Cloudflare D1 / Queues

## Status
- Phase 0 scaffolded. Implementation begins in Phase 2 (Week 3).
