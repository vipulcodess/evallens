import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RunDiffView } from "@/components/RunDiffView";
import * as downloadUtils from "@/lib/download";

vi.mock("@clerk/nextjs", () => ({
  useAuth: () => ({
    isLoaded: true,
    isSignedIn: true,
    userId: "user_alice",
    orgId: null,
    getToken: vi.fn().mockResolvedValue("tok_test"),
  }),
}));

const SAMPLE_RUNS = [
  {
    id: "run_target_v2",
    name: "Prompt v2",
    corpus_id: "default",
    dataset_id: "ds_1",
    model: "openai/gpt-4o-mini",
    provider: "openrouter",
    status: "completed",
    scope_key: "user:user_alice",
    created_by: "user_alice",
    org_id: null,
    total_cases: 3,
    completed_cases: 3,
    failed_cases: 0,
    metrics: { avg_faithfulness: 0.77, avg_judge_score: 0.78, p95_latency_ms: 210 },
    created_at: "2026-12-18T11:00:00Z",
  },
  {
    id: "run_base_v1",
    name: "Prompt v1",
    corpus_id: "default",
    dataset_id: "ds_1",
    model: "openai/gpt-4o-mini",
    provider: "openrouter",
    status: "completed",
    scope_key: "user:user_alice",
    created_by: "user_alice",
    org_id: null,
    total_cases: 3,
    completed_cases: 3,
    failed_cases: 0,
    metrics: { avg_faithfulness: 0.75, avg_judge_score: 0.75, p95_latency_ms: 280 },
    created_at: "2026-12-18T10:00:00Z",
  },
];

const SAMPLE_DIFF = {
  base_run: {
    run_id: "run_base_v1",
    name: "Prompt v1",
    corpus_id: "default",
    dataset_id: "ds_1",
    model: "openai/gpt-4o-mini",
    provider: "openrouter",
    status: "completed",
    total_cases: 3,
    completed_cases: 3,
    failed_cases: 0,
    metrics: { avg_faithfulness: 0.75, avg_judge_score: 0.75, p95_latency_ms: 280 },
    created_at: "2026-12-18T10:00:00Z",
    started_at: null,
    completed_at: "2026-12-18T10:01:00Z",
  },
  target_run: {
    run_id: "run_target_v2",
    name: "Prompt v2",
    corpus_id: "default",
    dataset_id: "ds_1",
    model: "openai/gpt-4o-mini",
    provider: "openrouter",
    status: "completed",
    total_cases: 3,
    completed_cases: 3,
    failed_cases: 0,
    metrics: { avg_faithfulness: 0.77, avg_judge_score: 0.78, p95_latency_ms: 210 },
    created_at: "2026-12-18T11:00:00Z",
    started_at: null,
    completed_at: "2026-12-18T11:01:00Z",
  },
  primary_metric: null,
  available_metrics: ["judge_overall", "faithfulness", "mrr"],
  metric_deltas: { avg_faithfulness: 0.02, avg_judge_score: 0.03, p95_latency_ms: -70 },
  improved_metrics: ["avg_faithfulness", "avg_judge_score", "p95_latency_ms"],
  regressed_metrics: [],
  counts: {
    total_cases: 3,
    matched_cases: 3,
    improved_cases: 1,
    regressed_cases: 1,
    mixed_cases: 0,
    unchanged_cases: 1,
    added_cases: 0,
    removed_cases: 0,
  },
  cases: [
    {
      case_id: "case_regressed",
      question: "How does RRF weight lexical hits?",
      expected_answer: "It sums 1 / (k + rank) across dense and BM25 lists.",
      change_status: "regressed",
      change_reason: "Regressed on faithfulness",
      base_status: "completed",
      target_status: "completed",
      base_answer: "RRF sums 1 / (k + rank) across dense and BM25 [1].",
      target_answer: "RRF averages raw cosine similarity directly.",
      base_error: null,
      target_error: null,
      base_scores: { faithfulness: 0.95, mrr: 1.0 },
      target_scores: { faithfulness: 0.35, mrr: 1.0 },
      score_deltas: { faithfulness: -0.6, mrr: 0.0 },
      net_score_delta: -0.3,
      improved_metrics: [],
      regressed_metrics: ["faithfulness"],
      base_latency_ms: 140,
      target_latency_ms: 165,
      latency_delta_ms: 25,
      base_tokens: 110,
      target_tokens: 120,
      tokens_delta: 10,
      base_cost_usd: 0.001,
      target_cost_usd: 0.001,
      cost_delta_usd: 0.0,
      base_cited_indices: [1],
      target_cited_indices: [],
      base_retrieved_chunk_ids: ["chunk_rrf"],
      target_retrieved_chunk_ids: ["chunk_rrf"],
      base_judge: {
        judge_provider: "openrouter",
        judge_model: "openai/gpt-4o-mini",
        faithfulness: { score: 0.95, reason: "All claims grounded." },
        judge_latency_ms: 50,
        judge_tokens: 20,
      },
      target_judge: {
        judge_provider: "openrouter",
        judge_model: "openai/gpt-4o-mini",
        faithfulness: { score: 0.35, reason: "Unsupported claim about cosine similarity." },
        judge_latency_ms: 50,
        judge_tokens: 20,
      },
    },
    {
      case_id: "case_improved",
      question: "What does Clerk scoping isolate?",
      expected_answer: "Documents, corpora, datasets, and eval runs by user or org.",
      change_status: "improved",
      change_reason: "Improved on faithfulness",
      base_status: "completed",
      target_status: "completed",
      base_answer: "Clerk only handles login UI.",
      target_answer: "Clerk scopes documents, corpora, datasets, and eval runs by user or org [1].",
      base_error: null,
      target_error: null,
      base_scores: { faithfulness: 0.4, mrr: 1.0 },
      target_scores: { faithfulness: 0.95, mrr: 1.0 },
      score_deltas: { faithfulness: 0.55, mrr: 0.0 },
      net_score_delta: 0.275,
      improved_metrics: ["faithfulness"],
      regressed_metrics: [],
      base_latency_ms: 280,
      target_latency_ms: 190,
      latency_delta_ms: -90,
      base_tokens: 100,
      target_tokens: 115,
      tokens_delta: 15,
      base_cost_usd: 0.001,
      target_cost_usd: 0.001,
      cost_delta_usd: 0.0,
      base_cited_indices: [],
      target_cited_indices: [1],
      base_retrieved_chunk_ids: ["chunk_clerk"],
      target_retrieved_chunk_ids: ["chunk_clerk"],
    },
    {
      case_id: "case_unchanged",
      question: "What formats are ingested?",
      expected_answer: "PDF, Markdown, and TXT.",
      change_status: "unchanged",
      change_reason: "Scores unchanged",
      base_status: "completed",
      target_status: "completed",
      base_answer: "PDF, Markdown, and TXT [1].",
      target_answer: "PDF, Markdown, and TXT [1].",
      base_error: null,
      target_error: null,
      base_scores: { faithfulness: 0.9, mrr: 1.0 },
      target_scores: { faithfulness: 0.9, mrr: 1.0 },
      score_deltas: { faithfulness: 0.0, mrr: 0.0 },
      net_score_delta: 0.0,
      improved_metrics: [],
      regressed_metrics: [],
      base_latency_ms: 120,
      target_latency_ms: 120,
      latency_delta_ms: 0,
      base_tokens: 90,
      target_tokens: 90,
      tokens_delta: 0,
      base_cost_usd: 0.001,
      target_cost_usd: 0.001,
      cost_delta_usd: 0.0,
      base_cited_indices: [1],
      target_cited_indices: [1],
      base_retrieved_chunk_ids: ["chunk_fmt"],
      target_retrieved_chunk_ids: ["chunk_fmt"],
    },
  ],
};

describe("RunDiffView", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads latest runs, renders regressed and improved cases, filters, swaps, and inspects answer diffs", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/eval-runs/diff")) {
        return new Response(JSON.stringify(SAMPLE_DIFF), { status: 200 });
      }
      if (url.includes("/api/eval-runs")) {
        return new Response(JSON.stringify(SAMPLE_RUNS), { status: 200 });
      }
      if (url.includes("/api/eval-datasets")) {
        return new Response(
          JSON.stringify([
            {
              id: "ds_1",
              name: "Golden RAG Suite",
              description: "",
              corpus_id: "default",
              case_count: 3,
              scope_key: "user:user_alice",
              created_by: "user_alice",
              org_id: null,
              created_at: "2026-12-18T09:00:00Z",
              updated_at: "2026-12-18T09:00:00Z",
            },
          ]),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    render(<RunDiffView />);

    await waitFor(() => {
      expect(screen.getByTestId("case-diff-card-case_regressed")).toBeInTheDocument();
    });

    // Auto-selected base=run_base_v1 and target=run_target_v2
    expect(
      fetchSpy.mock.calls.some((call) =>
        String(call[0]).includes(
          "/api/eval-runs/diff?base_run_id=run_base_v1&target_run_id=run_target_v2"
        )
      )
    ).toBe(true);

    expect(screen.getByText("How does RRF weight lexical hits?")).toBeInTheDocument();
    expect(screen.getByText("What does Clerk scoping isolate?")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Regressed (1)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Improved (1)" })).toBeInTheDocument();

    // Filter to Improved only
    fireEvent.click(screen.getByRole("button", { name: "Improved (1)" }));
    expect(screen.queryByTestId("case-diff-card-case_regressed")).not.toBeInTheDocument();
    expect(screen.getByTestId("case-diff-card-case_improved")).toBeInTheDocument();

    // Expand details to inspect Base vs Target answers
    fireEvent.click(screen.getByRole("button", { name: "Inspect Diff" }));
    expect(screen.getByText("Clerk only handles login UI.")).toBeInTheDocument();
    expect(
      screen.getByText("Clerk scopes documents, corpora, datasets, and eval runs by user or org [1].")
    ).toBeInTheDocument();

    // Swapping runs triggers a diff fetch with reversed base/target IDs
    fireEvent.click(screen.getByRole("button", { name: /Swap base and target runs/i }));
    await waitFor(() => {
      expect(
        fetchSpy.mock.calls.some((call) =>
          String(call[0]).includes(
            "/api/eval-runs/diff?base_run_id=run_target_v2&target_run_id=run_base_v1"
          )
        )
      ).toBe(true);
    });
  });

  it("exports Markdown and JSON run-diff reports with active filters", async () => {
    const downloadSpy = vi
      .spyOn(downloadUtils, "triggerFileDownload")
      .mockImplementation(() => {});

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/eval-runs/diff/report")) {
        const isJson = url.includes("format=json");
        return new Response(
          isJson ? JSON.stringify({ report_type: "run_diff" }) : "# Diff Report\n",
          {
            status: 200,
            headers: {
              "Content-Type": isJson
                ? "application/json; charset=utf-8"
                : "text/markdown; charset=utf-8",
              "Content-Disposition": isJson
                ? 'attachment; filename="evallens-run-diff-report.json"'
                : 'attachment; filename="evallens-run-diff-report.md"',
            },
          }
        );
      }
      if (url.includes("/api/eval-runs/diff")) {
        return new Response(JSON.stringify(SAMPLE_DIFF), { status: 200 });
      }
      if (url.includes("/api/eval-runs")) {
        return new Response(JSON.stringify(SAMPLE_RUNS), { status: 200 });
      }
      return new Response(JSON.stringify([]), { status: 200 });
    });

    render(<RunDiffView />);

    await waitFor(() => {
      expect(screen.getByTestId("case-diff-card-case_regressed")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Regressed (1)" }));
    fireEvent.click(screen.getByRole("button", { name: "Export Markdown" }));

    await waitFor(() => {
      expect(downloadSpy).toHaveBeenCalledWith(
        "# Diff Report\n",
        "evallens-run-diff-report.md",
        "text/markdown; charset=utf-8"
      );
    });
    expect(screen.getByText("Exported evallens-run-diff-report.md")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }));
    await waitFor(() => {
      expect(downloadSpy).toHaveBeenCalledWith(
        JSON.stringify({ report_type: "run_diff" }),
        "evallens-run-diff-report.json",
        "application/json; charset=utf-8"
      );
    });
  });
});
