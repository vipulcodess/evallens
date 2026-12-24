# EvalLens — Production RAG & LLM Benchmarking Studio

EvalLens is a citation-grounded document Q&A engine paired with an **automated RAG & LLM evaluation studio**. Upload PDF, Markdown, or TXT documents, query them with hybrid retrieval (dense embeddings + Okapi BM25 + Reciprocal Rank Fusion + reranking) and inline `[1]`, `[2]` source-chunk citations, and benchmark OpenRouter models side-by-side on faithfulness, answer relevance, context recall, MRR, Recall@K, p95 latency, and cost per 1k queries.

## Key Capabilities

- **Document Ingestion & Provenance Chunking:** Parses PDF (`pypdf`), Markdown, and plain text into overlapping semantic chunks (`chunk_size=800`, `chunk_overlap=150` by default) with character offsets, page numbers, and section headings.
- **Hybrid Retrieval + Reranking:** Combines dense vector similarity (local hashed embeddings or OpenRouter HTTP embeddings) and Okapi BM25 lexical scoring via Reciprocal Rank Fusion (`rrf_k=60`), followed by cross-interaction reranking.
- **Citation-Grounded SSE Streaming:** `POST /api/query` streams `sources`, `token`, `citations`, `done`, and `error` SSE frames to a Next.js split-pane viewer where clickable `[n]` citation badges highlight the exact source chunk.
- **Golden Datasets & Hybrid Scoring:** Author or import JSON, JSONL, or CSV golden evaluation datasets with expected answers and source chunk IDs; score runs with both **LLM-as-a-judge** (`Faithfulness`, `Answer Relevance`, `Context Recall`) and **deterministic IR metrics** (`MRR`, `Recall@K`, `Recall@1/3/5/10`, `Hit@K`).
- **Model Comparison, Regression Diffs & Reports:** Persist runs and per-question scores in SQLite (`EVALLENS_EVAL_DB_PATH`), compare OpenRouter models side-by-side with Pareto optimality and SVG latency/cost tradeoff charts, inspect run-to-run case diffs, and export Markdown or JSON benchmark reports.
- **Multi-Tenant Auth & Isolation:** Clerk RS256 JWT (`JWKS` / PEM) authentication and organization `scope_key` isolation across corpora, documents, datasets, and eval runs (with optional local dev bypass when `EVALLENS_AUTH_REQUIRED=false`).

---

## Architecture

### System Overview

```mermaid
flowchart LR
  subgraph Client["Next.js 16 Frontend · frontend/ (StudioWorkspace)"]
    Split["SplitPaneWorkspace\n(Q&A + Citation Badges + Doc Viewer)"]
    Datasets["EvalDatasetEditor\n(JSON/JSONL/CSV + Chunk Picker)"]
    Matrix["ModelComparisonMatrix\n(Accuracy vs p95 vs Cost/1k)"]
    Diff["RunDiffView\n(Regressed / Improved Cases)"]
    ClerkUI["Clerk Auth + OrganizationSwitcher"]
    ClerkUI --> Split
    ClerkUI --> Datasets
    ClerkUI --> Matrix
    ClerkUI --> Diff
  end

  subgraph Edge["Cloudflare Workers · @opennextjs/cloudflare"]
    Worker["evallens-frontend\n(frontend/wrangler.jsonc)"]
  end

  subgraph API["FastAPI Backend · backend/app/"]
    Auth["ClerkVerifier\n(RS256 JWKS / PEM + scope_key)"]
    Ingest["IngestionService\n(PDF/MD/TXT + Semantic Chunking)"]
    Search["HybridSearchService\n(Dense + BM25 + RRF + Reranker)"]
    Query["QueryService\n(SSE /api/query + Citation Spans)"]
    Runner["EvalRunnerService\n(Async Bounded-Concurrency Runner)"]
    EvalAnalytics["Scoring & Reports\n(IR Metrics + Judge + Matrix + Diff)"]
    Auth --> Ingest
    Auth --> Search
    Auth --> Query
    Auth --> Runner
    Runner --> EvalAnalytics
  end

  subgraph Storage["Persistence & External Services"]
    DB[("SQLite EvalRunStore\n(EVALLENS_EVAL_DB_PATH)")]
    Clerk["Clerk (Auth & Orgs)"]
    OpenRouter["OpenRouter API\n(Embeddings, LLMs, Judge)"]
  end

  Client <-->|"HTTPS / SSR"| Worker
  Client <-->|"Bearer JWT + REST / SSE"| Auth
  Auth -->|"JWKS Verify"| Clerk
  Search -->|"Embeddings / Rerank"| OpenRouter
  Query -->|"Streaming Completions"| OpenRouter
  Runner -->|"Model Executions & Judge"| OpenRouter
  Runner <-->|"Runs, Case Results & History"| DB
  EvalAnalytics <-->|"Compare, Diff & Export"| DB
```

### Hybrid RAG & Evaluation Flow

```mermaid
sequenceDiagram
  autonumber
  actor User
  participant UI as StudioWorkspace (Next.js)
  participant API as FastAPI Backend
  participant Search as HybridSearchService
  participant OR as OpenRouter / Local Provider
  participant DB as SQLite EvalRunStore

  User->>UI: Upload docs & ask question (or launch eval)
  UI->>API: POST /api/documents/ingest
  API-->>UI: Document chunks + provenance metadata
  UI->>API: POST /api/query (SSE)
  API->>Search: Dense embeddings + BM25 -> RRF (k=60) -> Rerank
  Search-->>API: Top-K ranked chunks [1]..[k]
  API-->>UI: SSE event: sources
  API->>OR: Grounded prompt with [1]..[k] context
  loop Token Stream
    OR-->>API: Delta tokens + usage
    API-->>UI: SSE event: token
  end
  API-->>UI: SSE event: citations + done
  User->>UI: Trigger multi-model benchmark (POST /api/eval-runs/compare/execute)
  API->>OR: Execute dataset across OpenRouter models + LLM Judge
  API->>DB: Persist runs, deterministic IR metrics (MRR, Recall@K) & judge scores
  API-->>UI: Comparison matrix, run diff & Markdown/JSON reports
```

---

## Sample Benchmark Table

The table below illustrates the side-by-side comparison matrix produced by `GET /api/eval-runs/compare` and `GET /api/eval-runs/compare/report` for a **25-question golden RAG dataset** (`top_k=5`, `rrf_k=60`, reranking enabled) across models registered in `OPENROUTER_MODEL_CATALOG` (`backend/app/services/model_comparison.py`). Values are **illustrative sample outputs** demonstrating the schema and tradeoff columns rather than live hosted run measurements.

| Model | Judge Overall | Faithfulness | Answer Relevance | Context Recall | MRR | Recall@5 | Avg Latency | p95 Latency | Cost / 1k Queries | Pareto Optimal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `anthropic/claude-3.5-sonnet` | 91.4% | 93.2% | 91.8% | 89.2% | 0.864 | 92.0% | 1.62 s | 2.48 s | $6.90 | Yes |
| `openai/gpt-4o` | 90.1% | 91.5% | 90.6% | 88.2% | 0.864 | 92.0% | 1.38 s | 2.15 s | $5.10 | Yes |
| `google/gemini-2.5-pro` | 89.8% | 91.0% | 90.2% | 88.2% | 0.864 | 92.0% | 1.54 s | 2.34 s | $3.65 | Yes |
| `google/gemini-2.5-flash` | 85.6% | 87.1% | 86.0% | 83.7% | 0.864 | 92.0% | 620 ms | 980 ms | $0.33 | Yes |
| `openai/gpt-4o-mini` | 84.9% | 86.4% | 85.2% | 83.1% | 0.864 | 92.0% | 590 ms | 920 ms | $0.34 | Yes |
| `deepseek/deepseek-chat` | 84.2% | 85.5% | 84.8% | 82.3% | 0.864 | 92.0% | 740 ms | 1.18 s | $0.24 | Yes |
| `anthropic/claude-3.5-haiku` | 83.7% | 85.0% | 84.1% | 82.0% | 0.864 | 92.0% | 690 ms | 1.09 s | $1.85 | No |

> **Notes on Metrics:**
> - **Deterministic IR (`MRR`, `Recall@5`, `Recall@1/3/10`, `Hit@K`)** depends on the retrieval pipeline (`HybridSearchService`), so identical retrieval settings yield consistent retrieval scores across generator models while isolating generation quality, citation coverage, latency, and cost.
> - **Cost / 1k Queries** uses provider-reported usage when available and falls back to `OPENROUTER_MODEL_CATALOG` token rates (`prompt_cost_per_1m_usd`, `completion_cost_per_1m_usd`).
> - **Pareto Optimal** marks non-dominated models across higher accuracy, lower p95 latency, and lower cost per 1k queries.

---

## API Overview

Interactive OpenAPI docs are available at `/api/docs` (schema at `/api/openapi.json`).

| Group | Endpoints | Purpose |
| :--- | :--- | :--- |
| **Health & Auth** | `GET /health`, `GET /api/health`, `GET /api/auth/me` | Liveness probes and Clerk user/org scope inspection |
| **Corpora** | `POST / GET /api/corpora`, `GET / DELETE /api/corpora/{corpus_id}` | Manage user/org-scoped document corpora (`?cascade=true` supported) |
| **Documents** | `POST /api/documents/ingest`, `GET /api/documents`, `GET / DELETE /api/documents/{document_id}` | Ingest PDF/MD/TXT files into semantic chunks and inspect chunk spans |
| **Search & Query** | `POST /api/search`, `POST /api/query` | Hybrid dense + BM25 + RRF + rerank retrieval and SSE citation streaming |
| **Eval Datasets** | `POST / GET /api/eval-datasets`, `POST /api/eval-datasets/import`, `GET / PUT / DELETE /api/eval-datasets/{dataset_id}` | Create, edit, and import JSON/JSONL/CSV golden eval datasets |
| **Eval Execution** | `POST / GET /api/eval-runs`, `POST /api/eval-runs/execute`, `POST /api/eval-runs/{run_id}/execute`, `POST /api/eval-runs/{run_id}/cancel`, `POST /api/eval-runs/{run_id}/judge` | Launch, cancel, and re-judge async dataset runs on any OpenRouter model |
| **History, Compare & Reports** | `GET /api/eval-runs/history`, `GET /api/eval-runs/cases/{case_id}/history`, `GET / POST /api/eval-runs/compare`, `GET /api/eval-runs/compare/report`, `GET /api/eval-runs/diff`, `GET /api/eval-runs/diff/report`, `GET /api/eval-runs/{run_id}/report` | Regression history, multi-model matrix, case-level diffs, and Markdown/JSON report downloads |

---

## Setup Instructions

### Prerequisites

- **Python** `>=3.11` (developed on Python 3.12)
- **Node.js** `>=22` and **pnpm**
- **Docker & Docker Compose** (optional, for containerized deployment)
- **OpenRouter API key** (optional for local mode — EvalLens automatically falls back to deterministic local embeddings, reranker, grounded LLM, and judge when `EVALLENS_OPENROUTER_API_KEY` is empty)
- **Clerk application keys** (optional for local dev when `EVALLENS_AUTH_REQUIRED=false`)

### 1. Environment Configuration

Copy the root environment template (and `.dev.vars.example` if previewing on Cloudflare Workers):

```bash
cp .env.example .env
```

Key variables in [`.env.example`](.env.example):

| Variable | Default / Example | Description |
| :--- | :--- | :--- |
| `EVALLENS_ENVIRONMENT` | `development` | Runtime environment (`development` or `production`) |
| `EVALLENS_CORS_ORIGINS` | `["http://localhost:3000"]` | Allowed CORS origins for the FastAPI backend |
| `EVALLENS_OPENROUTER_API_KEY` | `""` | OpenRouter key for live LLM/embedding/judge calls; leave empty for deterministic local fallback |
| `EVALLENS_EVAL_DB_PATH` | `data/evallens.db` | SQLite path for persisted eval runs, case results, and regression history |
| `EVALLENS_AUTH_REQUIRED` | `true` | Enforce Clerk RS256 JWT verification (`false` enables local anonymous dev scope) |
| `EVALLENS_CLERK_JWKS_URL` | `""` | Clerk JWKS endpoint URL (or provide `EVALLENS_CLERK_PEM_PUBLIC_KEY`) |
| `EVALLENS_CLERK_ISSUER` | `""` | Expected Clerk JWT `iss` claim |
| `EVALLENS_CLERK_AUTHORIZED_PARTIES` | `["http://localhost:3000"]` | Allowed Clerk `azp` origins |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend base URL used by the Next.js frontend |
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | `""` | Clerk publishable key (when unset, frontend runs in unconfigured local mode) |
| `CLERK_SECRET_KEY` | `""` | Clerk server secret key for Next.js middleware/SSR |

### 2. Local Development (Backend + Frontend)

#### Backend (FastAPI)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend (Next.js 16)

```bash
cd frontend
pnpm install
pnpm dev
```

Open `http://localhost:3000` for the EvalLens Studio UI and `http://localhost:8000/api/docs` for the FastAPI Swagger UI.

### 3. Lint, Typecheck & Test Suite

Run all backend and frontend checks from the repository root via [`Makefile`](Makefile):

```bash
make check
```

Individual targets:

```bash
make lint             # ruff check . (backend) + eslint . (frontend)
make typecheck        # mypy app (backend strict) + tsc --noEmit (frontend)
make test             # pytest (backend) + vitest run (frontend)
make build            # next build (frontend)
make build-cloudflare # opennextjs-cloudflare build + wrangler deploy --dry-run
```

### 4. Docker Compose Deployment

Run both services with persistent SQLite storage (`evallens_data:/app/data`) and container healthchecks using [`docker-compose.yml`](docker-compose.yml), [`backend/Dockerfile`](backend/Dockerfile), and [`frontend/Dockerfile`](frontend/Dockerfile):

```bash
cp .env.example .env
# Populate OpenRouter / Clerk keys (or set EVALLENS_AUTH_REQUIRED=false for local testing)
docker compose up --build
```

- Frontend: `http://localhost:3000` (override with `EVALLENS_FRONTEND_PORT`)
- Backend: `http://localhost:8000` (override with `EVALLENS_BACKEND_PORT`)

### 5. Cloudflare Workers Deployment (Frontend)

The Next.js frontend is configured for Cloudflare Workers via `@opennextjs/cloudflare` ([`frontend/wrangler.jsonc`](frontend/wrangler.jsonc), [`frontend/open-next.config.ts`](frontend/open-next.config.ts)):

```bash
cd frontend
cp .dev.vars.example .dev.vars
# Set NEXT_PUBLIC_API_URL in wrangler.jsonc (or .dev.vars) to your deployed FastAPI backend URL
pnpm build:cloudflare
pnpm exec wrangler deploy --dry-run
pnpm deploy
```
