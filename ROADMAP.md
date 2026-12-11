# EvalLens Roadmap (Weeks 3–5)

## Week 3: Ingestion & Hybrid RAG Pipeline
- [x] **Day 17:** Initialize FastAPI backend + Next.js frontend structure with lint, typecheck, and pytest/vitest setup.
- [x] **Day 18:** Build document ingestion service (PDF, Markdown, TXT) with overlapping semantic chunking and metadata extraction.
- [x] **Day 19:** Implement hybrid search combining dense vector embeddings and BM25 lexical scoring with Reciprocal Rank Fusion (RRF).
- [x] **Day 20:** Add reranking layer and retrieval unit tests on a sample corpus.
- [x] **Day 21:** Build citation-grounded SSE `/api/query` endpoint returning inline `[1]`, `[2]` chunk references.
- [x] **Day 22:** Integrate Clerk auth so documents, corpora, and eval runs are user/org-scoped.

## Week 4: Citation UI & Automated Eval Engine
- [ ] **Day 23:** Build Next.js split-pane Q&A + Document Viewer with clickable citation badges highlighting source chunks.
- [ ] **Day 24:** Design golden eval dataset schema (question, expected answer, expected source chunk IDs) and upload/editor UI.
- [ ] **Day 25:** Build async eval runner in FastAPI executing a dataset against any OpenRouter model.
- [ ] **Day 26:** Implement LLM-as-a-judge metrics: Faithfulness (groundedness), Answer Relevance, and Context Recall.
- [ ] **Day 27:** Add deterministic retrieval metrics (MRR, Recall@K) alongside LLM-judge scores.
- [ ] **Day 28:** Persist eval runs and per-question scores in database for historical regression tracking.

## Week 5: Multi-Model Benchmarking, Tests & Deploy
- [ ] **Day 29:** Build side-by-side OpenRouter model comparison matrix (accuracy vs. p95 latency vs. cost per 1k queries).
- [ ] **Day 30:** Add run-to-run diff view highlighting improved and regressed test cases.
- [ ] **Day 31:** Add exportable Markdown/JSON benchmark reports.
- [ ] **Day 32:** Write comprehensive tests for chunking, RRF fusion, citation parsing, and eval scoring.
- [ ] **Day 33:** Add Docker / Cloudflare deployment configuration and verify production build.
- [ ] **Day 34:** Polish `README.md` with architecture diagram, sample benchmark table, and setup instructions.
