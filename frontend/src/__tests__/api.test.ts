import { afterEach, describe, expect, it, vi } from "vitest";
import {
  createCorpus,
  createEvalDataset,
  deleteDocument,
  deleteEvalDataset,
  executeModelBenchmark,
  exportEvalRunDiffReport,
  exportEvalRunReport,
  exportModelComparisonReport,
  fetchAuthMe,
  fetchEvalCaseHistory,
  fetchEvalRunDiff,
  fetchEvalRunHistory,
  fetchModelComparison,
  getDocument,
  getEvalDataset,
  importEvalDataset,
  ingestDocument,
  listCorpora,
  listDocuments,
  listEvalDatasets,
  listEvalRuns,
  streamQuery,
  updateEvalDataset,
} from "@/lib/api";

function makeSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

describe("authenticated API client helpers", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("attaches Bearer token for corpora, documents, eval runs, and auth introspection", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url.endsWith("/api/auth/me")) {
          return new Response(
            JSON.stringify({
              user_id: "user_1",
              org_id: "org_1",
              org_role: "org:admin",
              org_slug: "acme",
              session_id: "sess_1",
              owner_type: "org",
              owner_id: "org_1",
              scope_key: "org:org_1",
              is_authenticated: true,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      });

    const auth = await fetchAuthMe("jwt_abc", "http://api.test");
    expect(auth.scope_key).toBe("org:org_1");

    await listCorpora("jwt_abc", "http://api.test");
    await listDocuments("jwt_abc", "rag-docs", "http://api.test");
    await listEvalRuns("jwt_abc", "rag-docs", "http://api.test");

    expect(fetchSpy).toHaveBeenCalledTimes(4);
    expect(fetchSpy.mock.calls[1]?.[0]).toBe("http://api.test/api/corpora");
    expect(fetchSpy.mock.calls[2]?.[0]).toBe("http://api.test/api/documents?corpus_id=rag-docs");
    expect(fetchSpy.mock.calls[3]?.[0]).toBe("http://api.test/api/eval-runs?corpus_id=rag-docs");

    for (const call of fetchSpy.mock.calls) {
      const headers = new Headers((call[1] as RequestInit | undefined)?.headers);
      expect(headers.get("Authorization")).toBe("Bearer jwt_abc");
    }
  });

  it("rejects empty tokens and surfaces API error detail messages", async () => {
    await expect(fetchAuthMe("   ", "http://api.test")).rejects.toThrow(
      "Missing Clerk session token"
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "Invalid or expired Clerk token" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(listCorpora("expired_jwt", "http://api.test")).rejects.toThrow(
      "Invalid or expired Clerk token"
    );
  });

  it("supports document detail, ingestion, deletion, and corpus creation", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = String(input);
        if (url.endsWith("/api/corpora") && init?.method === "POST") {
          return new Response(
            JSON.stringify({
              id: "research",
              name: "Research",
              description: "",
              scope_key: "default",
              created_by: "local",
              org_id: null,
              document_count: 0,
              chunk_count: 0,
              created_at: "2026-12-12T00:00:00Z",
            }),
            { status: 201 }
          );
        }
        if (url.endsWith("/api/documents/ingest")) {
          return new Response(
            JSON.stringify({
              id: "doc_1",
              corpus_id: "research",
              scope_key: "default",
              created_by: "local",
              org_id: null,
              chunk_count: 1,
              metadata: {
                filename: "notes.md",
                format: "markdown",
                size_bytes: 12,
                word_count: 2,
                char_count: 12,
              },
              chunks: [],
            }),
            { status: 201 }
          );
        }
        if (url.endsWith("/api/documents/doc_1") && init?.method === "GET") {
          return new Response(
            JSON.stringify({
              id: "doc_1",
              corpus_id: "research",
              scope_key: "default",
              created_by: "local",
              org_id: null,
              raw_text: "hello world",
              chunk_count: 1,
              metadata: {
                filename: "notes.md",
                format: "markdown",
                size_bytes: 12,
                word_count: 2,
                char_count: 11,
              },
              chunks: [],
            }),
            { status: 200 }
          );
        }
        return new Response(null, { status: 204 });
      });

    const corpus = await createCorpus({ name: "Research" }, null, "http://api.test");
    expect(corpus.id).toBe("research");

    const file = new File(["hello world"], "notes.md", { type: "text/markdown" });
    const ingested = await ingestDocument(file, { corpusId: "research" }, null, "http://api.test");
    expect(ingested.id).toBe("doc_1");

    const detail = await getDocument("doc_1", null, "http://api.test");
    expect(detail.raw_text).toBe("hello world");

    await deleteDocument("doc_1", null, "http://api.test");
    expect(fetchSpy).toHaveBeenCalledTimes(4);
  });

  it("parses chunked SSE frames from /api/query", async () => {
    const sourcesPayload = {
      query: "What is RRF?",
      corpus_id: null,
      reranked: true,
      reranker_model: "local-cross-encoder",
      sources: [
        {
          citation_index: 1,
          chunk_id: "chunk_1",
          document_id: "doc_1",
          filename: "rag.md",
          content: "RRF combines ranked lists.",
          char_start: 0,
          char_end: 25,
          page_number: null,
          section_heading: "Retrieval",
          rrf_score: 0.032,
          rerank_score: 0.91,
          dense_score: 0.85,
          bm25_score: 5.1,
        },
      ],
    };

    const sseBody = makeSseStream([
      `event: sources\ndata: ${JSON.stringify(sourcesPayload)}\n\n`,
      `event: token\ndata: ${JSON.stringify({ delta: "RRF combines " })}\n\n`,
      `event: token\ndata: ${JSON.stringify({ delta: "ranked lists [1]." })}\n\n`,
      `event: citations\ndata: ${JSON.stringify({
        answer: "RRF combines ranked lists [1].",
        citations: [
          {
            citation_index: 1,
            chunk_id: "chunk_1",
            document_id: "doc_1",
            start_char: 25,
            end_char: 28,
            marker: "[1]",
          },
        ],
        cited_indices: [1],
        invalid_indices: [],
      })}\n\n`,
      `event: done\ndata: ${JSON.stringify({
        model: "local-grounded",
        provider: "local",
        usage: { prompt_tokens: 40, completion_tokens: 10, total_tokens: 50, latency_ms: 12.5 },
      })}\n\n`,
    ]);

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(sseBody, { status: 200, headers: { "Content-Type": "text/event-stream" } })
    );

    const tokens: string[] = [];
    let citedCount = 0;

    const result = await streamQuery(
      { query: "What is RRF?", top_k: 5, rerank: true },
      {
        onToken: (ev) => tokens.push(ev.delta),
        onCitations: (ev) => {
          citedCount = ev.cited_indices.length;
        },
      },
      { token: "jwt_123", baseUrl: "http://api.test" }
    );

    expect(tokens).toEqual(["RRF combines ", "ranked lists [1]."]);
    expect(citedCount).toBe(1);
    expect(result.answer).toBe("RRF combines ranked lists [1].");
    expect(result.sources?.sources[0]?.chunk_id).toBe("chunk_1");
    expect(result.done?.usage.total_tokens).toBe(50);
  });

  it("throws when /api/query emits an SSE error event", async () => {
    const sseBody = makeSseStream([
      `event: error\ndata: ${JSON.stringify({ code: "llm_error", message: "Upstream timeout" })}\n\n`,
    ]);

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(sseBody, { status: 200, headers: { "Content-Type": "text/event-stream" } })
    );

    await expect(
      streamQuery({ query: "Failing query" }, {}, { baseUrl: "http://api.test" })
    ).rejects.toThrow("Upstream timeout");
  });

  it("supports golden eval dataset CRUD and file import endpoints", async () => {
    const sampleDataset = {
      id: "ds_1",
      name: "Golden RAG v1",
      description: "Core test suite",
      corpus_id: "default",
      case_count: 1,
      scope_key: "user:user_1",
      created_by: "user_1",
      org_id: null,
      created_at: "2026-12-13T00:00:00Z",
      updated_at: "2026-12-13T00:00:00Z",
      cases: [
        {
          id: "case_1",
          question: "What is RRF?",
          expected_answer: "Reciprocal Rank Fusion.",
          expected_source_chunk_ids: ["chunk_1"],
          tags: ["rag"],
          notes: "",
        },
      ],
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = String(input);
        if (url.endsWith("/api/eval-datasets") && init?.method === "GET") {
          return new Response(JSON.stringify([sampleDataset]), { status: 200 });
        }
        if (url.endsWith("/api/eval-datasets/ds_1") && init?.method === "GET") {
          return new Response(JSON.stringify(sampleDataset), { status: 200 });
        }
        if (url.endsWith("/api/eval-datasets") && init?.method === "POST") {
          return new Response(JSON.stringify(sampleDataset), { status: 201 });
        }
        if (url.endsWith("/api/eval-datasets/ds_1") && init?.method === "PUT") {
          return new Response(
            JSON.stringify({ ...sampleDataset, name: "Golden RAG v1.1" }),
            { status: 200 }
          );
        }
        if (url.endsWith("/api/eval-datasets/import") && init?.method === "POST") {
          return new Response(JSON.stringify(sampleDataset), { status: 201 });
        }
        return new Response(null, { status: 204 });
      });

    const list = await listEvalDatasets("jwt_1", undefined, "http://api.test");
    expect(list).toHaveLength(1);

    const fetched = await getEvalDataset("ds_1", "jwt_1", "http://api.test");
    expect(fetched.cases[0]?.expected_source_chunk_ids).toEqual(["chunk_1"]);

    const created = await createEvalDataset(
      {
        name: "Golden RAG v1",
        corpus_id: "default",
        cases: [
          {
            question: "What is RRF?",
            expected_answer: "Reciprocal Rank Fusion.",
            expected_source_chunk_ids: ["chunk_1"],
          },
        ],
      },
      "jwt_1",
      "http://api.test"
    );
    expect(created.id).toBe("ds_1");

    const updated = await updateEvalDataset(
      "ds_1",
      { name: "Golden RAG v1.1" },
      "jwt_1",
      "http://api.test"
    );
    expect(updated.name).toBe("Golden RAG v1.1");

    const file = new File([JSON.stringify(sampleDataset)], "golden.json", {
      type: "application/json",
    });
    const imported = await importEvalDataset(file, { corpusId: "default" }, "jwt_1", "http://api.test");
    expect(imported.id).toBe("ds_1");

    await deleteEvalDataset("ds_1", "jwt_1", "http://api.test");
    expect(fetchSpy).toHaveBeenCalledTimes(6);
  });

  it("fetches eval run history and per-question score history", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/api/eval-runs/history")) {
          return new Response(
            JSON.stringify({
              dataset_id: "ds_1",
              corpus_id: null,
              model: "openai/gpt-4o-mini",
              total_runs: 1,
              runs: [],
              latest_run_id: "eval_1",
              previous_run_id: null,
              regressed_cases_count: 0,
              improved_cases_count: 0,
            }),
            { status: 200 }
          );
        }
        return new Response(
          JSON.stringify({
            case_id: "case_1",
            question: "What is RRF?",
            total_entries: 1,
            entries: [],
          }),
          { status: 200 }
        );
      });

    const runHistory = await fetchEvalRunHistory(
      { datasetId: "ds_1", model: "openai/gpt-4o-mini", limit: 10 },
      "jwt_1",
      "http://api.test"
    );
    expect(runHistory.latest_run_id).toBe("eval_1");

    const caseHistory = await fetchEvalCaseHistory(
      "case_1",
      { datasetId: "ds_1", metric: "faithfulness" },
      "jwt_1",
      "http://api.test"
    );
    expect(caseHistory.case_id).toBe("case_1");
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "http://api.test/api/eval-runs/history?dataset_id=ds_1&model=openai%2Fgpt-4o-mini&limit=10"
    );
    expect(fetchSpy.mock.calls[1]?.[0]).toBe(
      "http://api.test/api/eval-runs/cases/case_1/history?dataset_id=ds_1&metric=faithfulness"
    );
  });

  it("fetches model comparison matrix and executes multi-model benchmarks", async () => {
    const sampleMatrix = {
      dataset_id: "ds_1",
      corpus_id: null,
      aggregation: "latest",
      sort_by: "accuracy",
      models: [],
      summary: {
        total_models: 0,
        total_runs_analyzed: 0,
        best_accuracy_model: null,
        fastest_p95_model: null,
        lowest_cost_model: null,
        best_value_model: null,
        pareto_optimal_models: [],
      },
      catalog_models: [],
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = String(input);
        if (url.includes("/api/eval-runs/compare/execute") && init?.method === "POST") {
          return new Response(
            JSON.stringify({
              dataset_id: "ds_1",
              models: ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet"],
              runs: [],
              comparison: sampleMatrix,
            }),
            { status: 202 }
          );
        }
        return new Response(JSON.stringify(sampleMatrix), { status: 200 });
      });

    const matrix = await fetchModelComparison(
      {
        datasetId: "ds_1",
        models: ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet"],
        aggregation: "average",
        sortBy: "cost_per_1k",
      },
      "jwt_1",
      "http://api.test"
    );
    expect(matrix.dataset_id).toBe("ds_1");
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "http://api.test/api/eval-runs/compare?dataset_id=ds_1&models=openai%2Fgpt-4o-mini&models=anthropic%2Fclaude-3.5-sonnet&aggregation=average&sort_by=cost_per_1k"
    );

    const bench = await executeModelBenchmark(
      {
        dataset_id: "ds_1",
        models: ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet"],
        wait: true,
      },
      "jwt_1",
      "http://api.test"
    );
    expect(bench.models).toEqual(["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet"]);
    expect(fetchSpy.mock.calls[1]?.[0]).toBe("http://api.test/api/eval-runs/compare/execute");
  });

  it("fetches run-to-run diff with optional metric and change filters", async () => {
    const sampleDiff = {
      base_run: {
        run_id: "run_1",
        name: "Baseline",
        corpus_id: "default",
        dataset_id: "ds_1",
        model: "openai/gpt-4o-mini",
        provider: "openrouter",
        status: "completed",
        total_cases: 2,
        completed_cases: 2,
        failed_cases: 0,
        metrics: { avg_faithfulness: 0.9 },
        created_at: "2026-12-18T09:00:00Z",
        started_at: null,
        completed_at: "2026-12-18T09:01:00Z",
      },
      target_run: {
        run_id: "run_2",
        name: "Candidate",
        corpus_id: "default",
        dataset_id: "ds_1",
        model: "openai/gpt-4o-mini",
        provider: "openrouter",
        status: "completed",
        total_cases: 2,
        completed_cases: 2,
        failed_cases: 0,
        metrics: { avg_faithfulness: 0.7 },
        created_at: "2026-12-18T10:00:00Z",
        started_at: null,
        completed_at: "2026-12-18T10:01:00Z",
      },
      primary_metric: "faithfulness",
      available_metrics: ["faithfulness"],
      metric_deltas: { avg_faithfulness: -0.2 },
      improved_metrics: [],
      regressed_metrics: ["avg_faithfulness"],
      counts: {
        total_cases: 2,
        matched_cases: 2,
        improved_cases: 0,
        regressed_cases: 1,
        mixed_cases: 0,
        unchanged_cases: 1,
        added_cases: 0,
        removed_cases: 0,
      },
      cases: [],
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(JSON.stringify(sampleDiff), { status: 200 }));

    const result = await fetchEvalRunDiff(
      {
        baseRunId: "run_1",
        targetRunId: "run_2",
        primaryMetric: "faithfulness",
        changeFilter: "regressed",
      },
      "jwt_1",
      "http://api.test"
    );

    expect(result.counts.regressed_cases).toBe(1);
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "http://api.test/api/eval-runs/diff?base_run_id=run_1&target_run_id=run_2&primary_metric=faithfulness&change_filter=regressed"
    );
  });

  it("exports Markdown and JSON benchmark reports for comparison, single run, and run diff", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response("# EvalLens Model Benchmark Report\n", {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            "Content-Disposition":
              'attachment; filename="evallens-model-comparison-report-ds_1.md"',
          },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ report_type: "eval_run", run: { run_id: "run_1" } }), {
          status: 200,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Disposition": 'attachment; filename="evallens-run-report-run_1.json"',
          },
        })
      )
      .mockResolvedValueOnce(
        new Response("# EvalLens Run Diff Report\n", {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            "Content-Disposition":
              'attachment; filename="evallens-run-diff-report-run_1-vs-run_2.md"',
          },
        })
      );

    const cmpExport = await exportModelComparisonReport(
      { datasetId: "ds_1", format: "markdown", includeCases: true },
      "jwt_1",
      "http://api.test"
    );
    expect(cmpExport.filename).toBe("evallens-model-comparison-report-ds_1.md");
    expect(cmpExport.content).toContain("# EvalLens Model Benchmark Report");
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "http://api.test/api/eval-runs/compare/report?format=markdown&download=true&dataset_id=ds_1&include_cases=true"
    );

    const runExport = await exportEvalRunReport(
      "run_1",
      { format: "json", includeCases: false },
      "jwt_1",
      "http://api.test"
    );
    expect(runExport.filename).toBe("evallens-run-report-run_1.json");
    expect(JSON.parse(runExport.content).report_type).toBe("eval_run");
    expect(fetchSpy.mock.calls[1]?.[0]).toBe(
      "http://api.test/api/eval-runs/run_1/report?format=json&download=true&include_cases=false"
    );

    const diffExport = await exportEvalRunDiffReport(
      {
        baseRunId: "run_1",
        targetRunId: "run_2",
        primaryMetric: "faithfulness",
        changeFilter: "regressed",
        format: "markdown",
      },
      "jwt_1",
      "http://api.test"
    );
    expect(diffExport.filename).toBe("evallens-run-diff-report-run_1-vs-run_2.md");
    expect(fetchSpy.mock.calls[2]?.[0]).toBe(
      "http://api.test/api/eval-runs/diff/report?base_run_id=run_1&target_run_id=run_2&format=markdown&download=true&primary_metric=faithfulness&change_filter=regressed"
    );
  });
});
