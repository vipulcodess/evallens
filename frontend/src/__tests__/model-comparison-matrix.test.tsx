import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ModelComparisonMatrix } from "@/components/ModelComparisonMatrix";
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

const SAMPLE_MATRIX = {
  dataset_id: "ds_1",
  corpus_id: null,
  aggregation: "latest",
  sort_by: "accuracy",
  models: [
    {
      model: "anthropic/claude-3.5-sonnet",
      provider: "openrouter",
      run_count: 1,
      run_ids: ["run_1"],
      latest_run_id: "run_1",
      latest_run_name: "Shootout · claude-3.5-sonnet",
      latest_run_at: "2026-12-18T10:00:00Z",
      dataset_id: "ds_1",
      corpus_id: "default",
      total_cases: 10,
      completed_cases: 10,
      failed_cases: 0,
      completion_rate: 1.0,
      accuracy_score: 0.94,
      accuracy_pct: 94.0,
      accuracy_source: "judge_overall",
      avg_faithfulness: 0.95,
      avg_answer_relevance: 0.94,
      avg_context_recall: 0.93,
      mrr: 0.9,
      recall_at_k: 0.95,
      citation_coverage_rate: 1.0,
      invalid_citation_rate: 0.0,
      avg_latency_ms: 610,
      p95_latency_ms: 890,
      avg_ttft_ms: 140,
      avg_prompt_tokens: 420,
      avg_completion_tokens: 120,
      avg_tokens_per_case: 540,
      total_cost_usd: 0.0306,
      avg_cost_per_query_usd: 0.00306,
      cost_per_1k_queries_usd: 3.06,
      cost_source: "measured",
      value_score: 72.4,
      is_pareto_optimal: true,
      badges: ["Top Accuracy", "Pareto Optimal"],
    },
    {
      model: "google/gemini-2.5-flash",
      provider: "openrouter",
      run_count: 1,
      run_ids: ["run_2"],
      latest_run_id: "run_2",
      latest_run_name: "Shootout · gemini-2.5-flash",
      latest_run_at: "2026-12-18T10:01:00Z",
      dataset_id: "ds_1",
      corpus_id: "default",
      total_cases: 10,
      completed_cases: 10,
      failed_cases: 0,
      completion_rate: 1.0,
      accuracy_score: 0.89,
      accuracy_pct: 89.0,
      accuracy_source: "judge_overall",
      avg_faithfulness: 0.9,
      avg_answer_relevance: 0.89,
      avg_context_recall: 0.88,
      mrr: 0.9,
      recall_at_k: 0.95,
      citation_coverage_rate: 1.0,
      invalid_citation_rate: 0.0,
      avg_latency_ms: 170,
      p95_latency_ms: 240,
      avg_ttft_ms: 55,
      avg_prompt_tokens: 420,
      avg_completion_tokens: 110,
      avg_tokens_per_case: 530,
      total_cost_usd: 0.00129,
      avg_cost_per_query_usd: 0.000129,
      cost_per_1k_queries_usd: 0.129,
      cost_source: "estimated",
      value_score: 93.4,
      is_pareto_optimal: true,
      badges: ["Fastest p95", "Lowest Cost", "Best Value", "Pareto Optimal"],
    },
  ],
  summary: {
    total_models: 2,
    total_runs_analyzed: 2,
    best_accuracy_model: "anthropic/claude-3.5-sonnet",
    fastest_p95_model: "google/gemini-2.5-flash",
    lowest_cost_model: "google/gemini-2.5-flash",
    best_value_model: "google/gemini-2.5-flash",
    pareto_optimal_models: ["anthropic/claude-3.5-sonnet", "google/gemini-2.5-flash"],
  },
  catalog_models: [
    {
      model: "openai/gpt-4o-mini",
      label: "GPT-4o mini",
      provider_family: "OpenAI",
      prompt_cost_per_1m_usd: 0.15,
      completion_cost_per_1m_usd: 0.6,
      context_window: 128000,
    },
    {
      model: "anthropic/claude-3.5-haiku",
      label: "Claude 3.5 Haiku",
      provider_family: "Anthropic",
      prompt_cost_per_1m_usd: 0.8,
      completion_cost_per_1m_usd: 4.0,
      context_window: 200000,
    },
    {
      model: "google/gemini-2.5-flash",
      label: "Gemini 2.5 Flash",
      provider_family: "Google",
      prompt_cost_per_1m_usd: 0.15,
      completion_cost_per_1m_usd: 0.6,
      context_window: 1000000,
    },
  ],
};

describe("ModelComparisonMatrix", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders side-by-side accuracy, p95 latency, cost/1k, and tradeoff chart", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input, init) => {
        const url = String(input);
        if (url.includes("/api/eval-runs/compare/execute") && init?.method === "POST") {
          return new Response(
            JSON.stringify({
              dataset_id: "ds_1",
              models: ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "google/gemini-2.5-flash"],
              runs: [
                {
                  id: "run_new_1",
                  name: "Golden RAG · openai/gpt-4o-mini",
                  corpus_id: "default",
                  dataset_id: "ds_1",
                  model: "openai/gpt-4o-mini",
                  status: "completed",
                  scope_key: "user:user_alice",
                  created_by: "user_alice",
                  org_id: null,
                  metrics: {},
                  created_at: "2026-12-18T10:02:00Z",
                },
              ],
              comparison: null,
            }),
            { status: 202 }
          );
        }
        if (url.includes("/api/eval-runs/compare")) {
          return new Response(JSON.stringify(SAMPLE_MATRIX), { status: 200 });
        }
        if (url.includes("/api/eval-datasets")) {
          return new Response(
            JSON.stringify([
              {
                id: "ds_1",
                name: "Golden RAG Suite",
                description: "",
                corpus_id: "default",
                case_count: 10,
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

    render(<ModelComparisonMatrix />);

    await waitFor(() => {
      expect(screen.getByText("94.0%")).toBeInTheDocument();
    });

    expect(screen.getByText("89.0%")).toBeInTheDocument();
    expect(screen.getByText("890 ms")).toBeInTheDocument();
    expect(screen.getByText("240 ms")).toBeInTheDocument();
    expect(screen.getByText("$3.06")).toBeInTheDocument();
    expect(screen.getByText("$0.13")).toBeInTheDocument();
    expect(screen.getByText(/2 Pareto-optimal models/)).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /accuracy versus p95 latency and cost scatter chart/i })
    ).toBeInTheDocument();

    // Changing sort re-fetches /api/eval-runs/compare with sort_by=cost_per_1k
    fireEvent.change(screen.getByLabelText("Sort models by"), {
      target: { value: "cost_per_1k" },
    });

    await waitFor(() => {
      expect(
        fetchSpy.mock.calls.some((call) =>
          String(call[0]).includes("/api/eval-runs/compare?aggregation=latest&sort_by=cost_per_1k")
        )
      ).toBe(true);
    });

    // Running benchmark triggers POST /api/eval-runs/compare/execute
    fireEvent.click(screen.getByRole("button", { name: /Run Benchmark \(3\)/i }));

    await waitFor(() => {
      const execCall = fetchSpy.mock.calls.find((call) =>
        String(call[0]).endsWith("/api/eval-runs/compare/execute")
      );
      expect(execCall).toBeDefined();
      const body = JSON.parse(String((execCall?.[1] as RequestInit | undefined)?.body));
      expect(body.dataset_id).toBe("ds_1");
      expect(body.models).toEqual([
        "openai/gpt-4o-mini",
        "anthropic/claude-3.5-haiku",
        "google/gemini-2.5-flash",
      ]);
    });
  });

  it("exports Markdown and JSON benchmark reports from the comparison matrix", async () => {
    const downloadSpy = vi
      .spyOn(downloadUtils, "triggerFileDownload")
      .mockImplementation(() => {});

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/api/eval-runs/compare/report")) {
          const isJson = url.includes("format=json");
          return new Response(
            isJson ? JSON.stringify({ report_type: "model_comparison" }) : "# Benchmark Report\n",
            {
              status: 200,
              headers: {
                "Content-Type": isJson
                  ? "application/json; charset=utf-8"
                  : "text/markdown; charset=utf-8",
                "Content-Disposition": isJson
                  ? 'attachment; filename="evallens-model-comparison-report.json"'
                  : 'attachment; filename="evallens-model-comparison-report.md"',
              },
            }
          );
        }
        if (url.includes("/api/eval-runs/compare")) {
          return new Response(JSON.stringify(SAMPLE_MATRIX), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      });

    render(<ModelComparisonMatrix />);

    await waitFor(() => {
      expect(screen.getByText("94.0%")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Export Markdown" }));
    await waitFor(() => {
      expect(downloadSpy).toHaveBeenCalledWith(
        "# Benchmark Report\n",
        "evallens-model-comparison-report.md",
        "text/markdown; charset=utf-8"
      );
    });
    expect(screen.getByText("Exported evallens-model-comparison-report.md")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }));
    await waitFor(() => {
      expect(downloadSpy).toHaveBeenCalledWith(
        JSON.stringify({ report_type: "model_comparison" }),
        "evallens-model-comparison-report.json",
        "application/json; charset=utf-8"
      );
    });
    expect(
      fetchSpy.mock.calls.some((call) =>
        String(call[0]).includes("/api/eval-runs/compare/report?format=json")
      )
    ).toBe(true);
  });
});
