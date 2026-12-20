"use client";

import { useAuth } from "@clerk/nextjs";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type BenchmarkReportFormat,
  type ComparisonAggregation,
  type ComparisonSortBy,
  type CorpusSummary,
  type EvalDatasetSummary,
  type EvalRunRecord,
  type ModelComparisonMatrixResponse,
  type ModelComparisonRow,
  type OpenRouterModelCatalogEntry,
  executeModelBenchmark,
  exportModelComparisonReport,
  fetchModelComparison,
  getEvalRun,
  listCorpora,
  listEvalDatasets,
} from "@/lib/api";
import { triggerFileDownload } from "@/lib/download";

const DEFAULT_FALLBACK_MODELS: OpenRouterModelCatalogEntry[] = [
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
  {
    model: "meta-llama/llama-3.3-70b-instruct",
    label: "Llama 3.3 70B Instruct",
    provider_family: "Meta",
    prompt_cost_per_1m_usd: 0.12,
    completion_cost_per_1m_usd: 0.3,
    context_window: 131072,
  },
];

function formatPercent(value: number | null | undefined, isAlreadyPct = false): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  const pct = isAlreadyPct ? value : value * 100;
  return `${pct.toFixed(1)}%`;
}

function formatLatencyMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  if (value >= 1000) {
    return `${(value / 1000).toFixed(2)} s`;
  }
  return `${Math.round(value)} ms`;
}

function formatCostPer1k(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  if (value === 0) {
    return "$0.00";
  }
  if (value < 0.01) {
    return `$${value.toFixed(4)}`;
  }
  return `$${value.toFixed(2)}`;
}

function shortModelName(model: string): string {
  const parts = model.split("/");
  return parts.length > 1 ? parts.slice(1).join("/") : model;
}

function badgeClassName(badge: string): string {
  switch (badge) {
    case "Top Accuracy":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "Fastest p95":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "Lowest Cost":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "Best Value":
      return "border-violet-500/40 bg-violet-500/15 text-violet-300";
    case "Pareto Optimal":
      return "border-teal-500/40 bg-teal-500/15 text-teal-300";
    default:
      return "border-zinc-700 bg-zinc-800 text-zinc-300";
  }
}

interface TradeoffChartProps {
  rows: ModelComparisonRow[];
}

function ModelTradeoffChart({ rows }: TradeoffChartProps) {
  const chartPoints = useMemo(() => {
    const valid = rows.filter((r) => r.accuracy_pct !== null);
    if (valid.length === 0) {
      return null;
    }

    const width = 640;
    const height = 240;
    const padLeft = 52;
    const padRight = 28;
    const padTop = 24;
    const padBottom = 38;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const latencies = valid.map((r) => r.p95_latency_ms);
    const minLat = Math.min(...latencies);
    const maxLat = Math.max(...latencies);
    const latSpan = maxLat - minLat || 1;
    const xDomainMin = Math.max(0, minLat - latSpan * 0.12);
    const xDomainMax = maxLat + latSpan * 0.15;

    const accuracies = valid.map((r) => r.accuracy_pct ?? 0);
    const minAcc = Math.max(0, Math.min(...accuracies) - 8);
    const maxAcc = Math.min(100, Math.max(...accuracies) + 6);
    const accSpan = maxAcc - minAcc || 10;

    const costs = valid
      .map((r) => r.cost_per_1k_queries_usd)
      .filter((c): c is number => c !== null);
    const maxCost = costs.length > 0 ? Math.max(...costs) : 0;

    const points = valid.map((row) => {
      const xRatio = (row.p95_latency_ms - xDomainMin) / (xDomainMax - xDomainMin || 1);
      const yRatio = ((row.accuracy_pct ?? 0) - minAcc) / accSpan;
      const cx = padLeft + xRatio * plotW;
      const cy = padTop + plotH - yRatio * plotH;
      const costRatio =
        row.cost_per_1k_queries_usd !== null && maxCost > 0
          ? row.cost_per_1k_queries_usd / maxCost
          : 0.25;
      const radius = 6 + costRatio * 10;
      return { row, cx, cy, radius };
    });

    const paretoPoints = points
      .filter((p) => p.row.is_pareto_optimal)
      .sort((a, b) => a.cx - b.cx);

    const paretoPolyline =
      paretoPoints.length >= 2
        ? paretoPoints.map((p) => `${p.cx.toFixed(1)},${p.cy.toFixed(1)}`).join(" ")
        : null;

    return {
      width,
      height,
      padLeft,
      padRight,
      padTop,
      padBottom,
      plotW,
      plotH,
      xDomainMin,
      xDomainMax,
      minAcc,
      maxAcc,
      points,
      paretoPolyline,
    };
  }, [rows]);

  if (!chartPoints) {
    return null;
  }

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-300">
            Accuracy vs. p95 Latency &amp; Cost / 1k Queries
          </h3>
          <p className="text-[11px] text-zinc-400">
            Top-left is ideal (higher accuracy, faster p95). Bubble size reflects USD cost per 1k
            queries.
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-zinc-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
            Pareto Optimal
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
            Other Models
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${chartPoints.width} ${chartPoints.height}`}
        className="h-56 w-full overflow-visible"
        role="img"
        aria-label="Model accuracy versus p95 latency and cost scatter chart"
      >
        {[0, 0.5, 1].map((step) => {
          const y = chartPoints.padTop + chartPoints.plotH * (1 - step);
          const accVal = chartPoints.minAcc + (chartPoints.maxAcc - chartPoints.minAcc) * step;
          return (
            <g key={`y-${step}`}>
              <line
                x1={chartPoints.padLeft}
                y1={y}
                x2={chartPoints.width - chartPoints.padRight}
                y2={y}
                stroke="#27272a"
                strokeDasharray="3 3"
              />
              <text
                x={chartPoints.padLeft - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-zinc-500 text-[10px]"
              >
                {accVal.toFixed(0)}%
              </text>
            </g>
          );
        })}

        {[0, 0.5, 1].map((step) => {
          const x = chartPoints.padLeft + chartPoints.plotW * step;
          const latVal =
            chartPoints.xDomainMin + (chartPoints.xDomainMax - chartPoints.xDomainMin) * step;
          return (
            <g key={`x-${step}`}>
              <line
                x1={x}
                y1={chartPoints.padTop}
                x2={x}
                y2={chartPoints.padTop + chartPoints.plotH}
                stroke="#27272a"
                strokeDasharray="3 3"
              />
              <text
                x={x}
                y={chartPoints.height - 10}
                textAnchor="middle"
                className="fill-zinc-500 text-[10px]"
              >
                {formatLatencyMs(latVal)}
              </text>
            </g>
          );
        })}

        {chartPoints.paretoPolyline && (
          <polyline
            fill="none"
            stroke="#10b981"
            strokeOpacity={0.55}
            strokeWidth={1.75}
            strokeDasharray="5 4"
            points={chartPoints.paretoPolyline}
          />
        )}

        {chartPoints.points.map(({ row, cx, cy, radius }) => {
          const fill = row.is_pareto_optimal ? "#10b981" : "#38bdf8";
          return (
            <g key={row.model}>
              <circle
                cx={cx}
                cy={cy}
                r={radius}
                fill={fill}
                fillOpacity={0.22}
                stroke={fill}
                strokeWidth={2}
              >
                <title>
                  {`${row.model} · Accuracy ${formatPercent(row.accuracy_pct, true)} · p95 ${formatLatencyMs(row.p95_latency_ms)} · Cost/1k ${formatCostPer1k(row.cost_per_1k_queries_usd)}`}
                </title>
              </circle>
              <circle cx={cx} cy={cy} r={3} fill={fill} />
              <text
                x={cx}
                y={cy - radius - 5}
                textAnchor="middle"
                className="fill-zinc-200 text-[10px] font-medium"
              >
                {shortModelName(row.model)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function ModelComparisonMatrix() {
  const { isLoaded, isSignedIn, userId, orgId, getToken } = useAuth();
  const getTokenRef = useRef(getToken);

  const [datasets, setDatasets] = useState<EvalDatasetSummary[]>([]);
  const [corpora, setCorpora] = useState<CorpusSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [selectedCorpusId, setSelectedCorpusId] = useState<string>("");
  const [aggregation, setAggregation] = useState<ComparisonAggregation>("latest");
  const [sortBy, setSortBy] = useState<ComparisonSortBy>("accuracy");

  const [matrix, setMatrix] = useState<ModelComparisonMatrixResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState<number>(0);

  const [selectedModels, setSelectedModels] = useState<string[]>([
    "openai/gpt-4o-mini",
    "anthropic/claude-3.5-haiku",
    "google/gemini-2.5-flash",
  ]);
  const [customModelInput, setCustomModelInput] = useState<string>("");
  const [judgeEnabled, setJudgeEnabled] = useState<boolean>(true);
  const [isExecuting, setIsExecuting] = useState<boolean>(false);
  const [activeRuns, setActiveRuns] = useState<EvalRunRecord[]>([]);
  const [benchmarkDatasetId, setBenchmarkDatasetId] = useState<string>("");
  const [exportingFormat, setExportingFormat] = useState<BenchmarkReportFormat | null>(null);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  useEffect(() => {
    getTokenRef.current = getToken;
  }, [getToken]);

  const resolveToken = useCallback(async (): Promise<string | null> => {
    if (!isSignedIn) {
      return null;
    }
    const token = await getTokenRef.current();
    return token ?? null;
  }, [isSignedIn]);

  const triggerRefresh = useCallback(() => {
    setRefreshTick((prev) => prev + 1);
  }, []);

  useEffect(() => {
    if (!isLoaded) {
      return;
    }

    let active = true;

    const loadComparison = async () => {
      setIsLoading(true);
      setErrorMessage(null);
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const [matrixRes, datasetRes, corporaRes] = await Promise.all([
          fetchModelComparison(
            {
              datasetId: selectedDatasetId || undefined,
              corpusId: selectedCorpusId || undefined,
              aggregation,
              sortBy,
            },
            token
          ),
          listEvalDatasets(token).catch(() => []),
          listCorpora(token).catch(() => []),
        ]);
        if (!active) {
          return;
        }
        setMatrix(matrixRes);
        setDatasets(Array.isArray(datasetRes) ? datasetRes : []);
        setCorpora(Array.isArray(corporaRes) ? corporaRes : []);

        if (Array.isArray(datasetRes) && datasetRes.length > 0) {
          setBenchmarkDatasetId((prev) =>
            prev && datasetRes.some((ds) => ds.id === prev) ? prev : datasetRes[0]!.id
          );
        }
      } catch (err) {
        if (active) {
          setErrorMessage(err instanceof Error ? err.message : "Failed to load model comparison.");
        }
      } finally {
        if (active) {
          setIsLoading(false);
        }
      }
    };

    void loadComparison();

    return () => {
      active = false;
    };
  }, [
    isLoaded,
    isSignedIn,
    userId,
    orgId,
    selectedDatasetId,
    selectedCorpusId,
    aggregation,
    sortBy,
    refreshTick,
  ]);

  const catalogModels = useMemo(() => {
    if (matrix && matrix.catalog_models.length > 0) {
      return matrix.catalog_models;
    }
    return DEFAULT_FALLBACK_MODELS;
  }, [matrix]);

  const toggleModelSelection = (modelId: string) => {
    setSelectedModels((prev) =>
      prev.includes(modelId) ? prev.filter((item) => item !== modelId) : [...prev, modelId]
    );
  };

  const addCustomModel = () => {
    const trimmed = customModelInput.trim();
    if (!trimmed) {
      return;
    }
    setSelectedModels((prev) => (prev.includes(trimmed) ? prev : [...prev, trimmed]));
    setCustomModelInput("");
  };

  const handleRunBenchmark = async () => {
    const targetDatasetId = benchmarkDatasetId || selectedDatasetId;
    if (!targetDatasetId) {
      setErrorMessage("Select a golden evaluation dataset before running a comparison benchmark.");
      return;
    }
    if (selectedModels.length === 0) {
      setErrorMessage("Select at least one OpenRouter model to benchmark.");
      return;
    }

    setIsExecuting(true);
    setErrorMessage(null);
    try {
      const token = await resolveToken();
      const response = await executeModelBenchmark(
        {
          dataset_id: targetDatasetId,
          models: selectedModels,
          corpus_id: selectedCorpusId || undefined,
          config: { judge_enabled: judgeEnabled },
          wait: false,
        },
        token
      );
      setActiveRuns(response.runs);

      const hasPending = response.runs.some(
        (run) => run.status === "queued" || run.status === "running"
      );
      if (!hasPending) {
        setIsExecuting(false);
        triggerRefresh();
        return;
      }

      const pollOnce = async () => {
        const pollToken = await resolveToken();
        const latest = await Promise.all(
          response.runs.map((r) => getEvalRun(r.id, pollToken).catch(() => r))
        );
        setActiveRuns(latest);
        const stillRunning = latest.some(
          (run) => run.status === "queued" || run.status === "running"
        );
        if (!stillRunning) {
          setIsExecuting(false);
          triggerRefresh();
          return;
        }
        window.setTimeout(() => {
          void pollOnce();
        }, 700);
      };

      window.setTimeout(() => {
        void pollOnce();
      }, 500);
    } catch (err) {
      setIsExecuting(false);
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to start multi-model benchmark."
      );
    }
  };

  const rows = matrix?.models ?? [];
  const summary = matrix?.summary;

  const handleExportReport = async (format: BenchmarkReportFormat) => {
    if (rows.length === 0) {
      return;
    }
    setExportingFormat(format);
    setErrorMessage(null);
    setExportStatus(null);
    try {
      const token = await resolveToken();
      const exported = await exportModelComparisonReport(
        {
          datasetId: selectedDatasetId || undefined,
          corpusId: selectedCorpusId || undefined,
          aggregation,
          sortBy,
          format,
          includeCases: true,
        },
        token
      );
      triggerFileDownload(exported.content, exported.filename, exported.contentType);
      setExportStatus(`Exported ${exported.filename}`);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to export benchmark report."
      );
    } finally {
      setExportingFormat(null);
    }
  };

  const findRow = (modelId: string | null | undefined) =>
    modelId ? rows.find((r) => r.model === modelId) : undefined;

  const bestAccuracyRow = findRow(summary?.best_accuracy_model);
  const fastestP95Row = findRow(summary?.fastest_p95_model);
  const lowestCostRow = findRow(summary?.lowest_cost_model);
  const bestValueRow = findRow(summary?.best_value_model);

  return (
    <section
      data-testid="model-comparison-matrix"
      className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-950/70 p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-zinc-800 pb-4">
        <div>
          <h2 className="text-base font-semibold text-zinc-100">
            OpenRouter Model Comparison Matrix
          </h2>
          <p className="mt-1 text-xs text-zinc-400">
            Compare evaluation accuracy, p95 latency, and cost per 1,000 queries side by side
            across OpenRouter models.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Dataset</span>
            <select
              aria-label="Filter by dataset"
              value={selectedDatasetId}
              onChange={(e) => setSelectedDatasetId(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              <option value="">All Datasets</option>
              {datasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.case_count})
                </option>
              ))}
            </select>
          </label>

          {corpora.length > 0 && (
            <label className="flex items-center gap-1.5 text-xs text-zinc-400">
              <span>Corpus</span>
              <select
                aria-label="Filter by corpus"
                value={selectedCorpusId}
                onChange={(e) => setSelectedCorpusId(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
              >
                <option value="">All Corpora</option>
                {corpora.map((corp) => (
                  <option key={corp.id} value={corp.id}>
                    {corp.name}
                  </option>
                ))}
              </select>
            </label>
          )}

          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Aggregation</span>
            <select
              aria-label="Aggregation mode"
              value={aggregation}
              onChange={(e) => setAggregation(e.target.value as ComparisonAggregation)}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              <option value="latest">Latest Run / Model</option>
              <option value="average">All Runs Average</option>
            </select>
          </label>

          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Sort</span>
            <select
              aria-label="Sort models by"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as ComparisonSortBy)}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              <option value="accuracy">Highest Accuracy</option>
              <option value="p95_latency">Lowest p95 Latency</option>
              <option value="cost_per_1k">Lowest Cost / 1k</option>
              <option value="value">Best Value Score</option>
            </select>
          </label>

          <button
            type="button"
            onClick={triggerRefresh}
            disabled={isLoading}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
          >
            {isLoading ? "Refreshing..." : "Refresh"}
          </button>

          <button
            type="button"
            onClick={() => void handleExportReport("markdown")}
            disabled={rows.length === 0 || exportingFormat !== null}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {exportingFormat === "markdown" ? "Exporting..." : "Export Markdown"}
          </button>

          <button
            type="button"
            onClick={() => void handleExportReport("json")}
            disabled={rows.length === 0 || exportingFormat !== null}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {exportingFormat === "json" ? "Exporting..." : "Export JSON"}
          </button>
        </div>
      </div>

      {exportStatus && (
        <div
          role="status"
          className="rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-200"
        >
          {exportStatus}
        </div>
      )}

      {errorMessage && (
        <div
          role="alert"
          className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200"
        >
          {errorMessage}
        </div>
      )}

      {/* Multi-model benchmark launcher */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-xs font-semibold text-zinc-200">
              Run Side-by-Side OpenRouter Benchmark
            </h3>
            <p className="text-[11px] text-zinc-400">
              Execute the same golden dataset across multiple models concurrently to populate the
              comparison matrix.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Benchmark dataset"
              value={benchmarkDatasetId}
              onChange={(e) => setBenchmarkDatasetId(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              {datasets.length === 0 ? (
                <option value="">No datasets available</option>
              ) : (
                datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.case_count} cases)
                  </option>
                ))
              )}
            </select>

            <label className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={judgeEnabled}
                onChange={(e) => setJudgeEnabled(e.target.checked)}
                className="accent-emerald-500"
              />
              LLM Judge
            </label>

            <button
              type="button"
              onClick={() => void handleRunBenchmark()}
              disabled={isExecuting || datasets.length === 0 || selectedModels.length === 0}
              className="rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isExecuting
                ? `Benchmarking ${selectedModels.length} models...`
                : `Run Benchmark (${selectedModels.length})`}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {catalogModels.map((entry) => {
            const active = selectedModels.includes(entry.model);
            return (
              <button
                key={entry.model}
                type="button"
                aria-pressed={active}
                onClick={() => toggleModelSelection(entry.model)}
                className={
                  active
                    ? "rounded-full border border-emerald-500/50 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200"
                    : "rounded-full border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-400 transition hover:border-zinc-500 hover:text-zinc-200"
                }
              >
                {entry.model}
                <span className="ml-1.5 text-[10px] opacity-70">
                  ${entry.prompt_cost_per_1m_usd}/${entry.completion_cost_per_1m_usd}
                </span>
              </button>
            );
          })}

          {selectedModels
            .filter((m) => !catalogModels.some((entry) => entry.model === m))
            .map((custom) => (
              <button
                key={custom}
                type="button"
                aria-pressed={true}
                onClick={() => toggleModelSelection(custom)}
                className="rounded-full border border-sky-500/50 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200"
              >
                {custom} ×
              </button>
            ))}

          <div className="ml-auto flex items-center gap-1.5">
            <input
              type="text"
              value={customModelInput}
              onChange={(e) => setCustomModelInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  addCustomModel();
                }
              }}
              placeholder="Add OpenRouter model ID..."
              aria-label="Custom OpenRouter model ID"
              className="w-48 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-100 placeholder:text-zinc-500"
            />
            <button
              type="button"
              onClick={addCustomModel}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-800"
            >
              Add
            </button>
          </div>
        </div>

        {activeRuns.length > 0 && (
          <div className="flex flex-wrap gap-2 border-t border-zinc-800/80 pt-2.5">
            {activeRuns.map((run) => (
              <span
                key={run.id}
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-300"
              >
                <span className="font-medium">{run.model}</span>
                <span className="text-zinc-500">·</span>
                <span
                  className={
                    run.status === "completed"
                      ? "text-emerald-400"
                      : run.status === "failed"
                        ? "text-rose-400"
                        : "text-amber-300"
                  }
                >
                  {run.status}
                </span>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Winner summary strip */}
      {rows.length > 0 && summary && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3.5">
            <div className="text-[11px] font-medium uppercase tracking-wide text-zinc-400">
              Top Accuracy
            </div>
            <div className="mt-1 truncate text-sm font-semibold text-emerald-300">
              {summary.best_accuracy_model ?? "—"}
            </div>
            <div className="mt-0.5 text-xs text-zinc-400">
              {formatPercent(bestAccuracyRow?.accuracy_pct, true)} overall accuracy
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3.5">
            <div className="text-[11px] font-medium uppercase tracking-wide text-zinc-400">
              Fastest p95 Latency
            </div>
            <div className="mt-1 truncate text-sm font-semibold text-sky-300">
              {summary.fastest_p95_model ?? "—"}
            </div>
            <div className="mt-0.5 text-xs text-zinc-400">
              {formatLatencyMs(fastestP95Row?.p95_latency_ms)} p95
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3.5">
            <div className="text-[11px] font-medium uppercase tracking-wide text-zinc-400">
              Lowest Cost / 1k Queries
            </div>
            <div className="mt-1 truncate text-sm font-semibold text-amber-300">
              {summary.lowest_cost_model ?? "—"}
            </div>
            <div className="mt-0.5 text-xs text-zinc-400">
              {lowestCostRow
                ? `${formatCostPer1k(lowestCostRow.cost_per_1k_queries_usd)} per 1k`
                : "No cost telemetry yet"}
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3.5">
            <div className="text-[11px] font-medium uppercase tracking-wide text-zinc-400">
              Best Value / Pareto Frontier
            </div>
            <div className="mt-1 truncate text-sm font-semibold text-violet-300">
              {summary.best_value_model ?? "—"}
            </div>
            <div className="mt-0.5 text-xs text-zinc-400">
              {summary.pareto_optimal_models.length} Pareto-optimal{" "}
              {summary.pareto_optimal_models.length === 1 ? "model" : "models"}
              {bestValueRow?.value_score !== null && bestValueRow?.value_score !== undefined
                ? ` · ${bestValueRow.value_score.toFixed(1)} pts`
                : ""}
            </div>
          </div>
        </div>
      )}

      {rows.length > 0 && <ModelTradeoffChart rows={rows} />}

      {/* Side-by-side matrix table */}
      {rows.length === 0 ? (
        <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-10 text-center">
          <p className="text-sm font-medium text-zinc-200">
            No completed model evaluation runs yet
          </p>
          <p className="mt-1 text-xs text-zinc-400">
            Select a golden eval dataset and two or more OpenRouter models above to generate a
            side-by-side accuracy, p95 latency, and cost-per-1k comparison matrix.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-zinc-800">
          <table className="min-w-full divide-y divide-zinc-800 text-left text-xs">
            <thead className="bg-zinc-900/90 text-[11px] uppercase tracking-wide text-zinc-400">
              <tr>
                <th className="px-4 py-3 font-medium">OpenRouter Model</th>
                <th className="px-4 py-3 font-medium">Accuracy</th>
                <th className="px-4 py-3 font-medium">Judge Breakdown</th>
                <th className="px-4 py-3 font-medium">Retrieval &amp; Citations</th>
                <th className="px-4 py-3 font-medium">p95 Latency</th>
                <th className="px-4 py-3 font-medium">Cost / 1k Queries</th>
                <th className="px-4 py-3 font-medium">Runs &amp; Cases</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/80 bg-zinc-950/50">
              {rows.map((row) => (
                <tr key={row.model} className="transition hover:bg-zinc-900/40">
                  <td className="px-4 py-3 align-top">
                    <div className="font-semibold text-zinc-100">{row.model}</div>
                    <div className="mt-0.5 text-[11px] text-zinc-500">
                      {row.provider ?? "openrouter"} · latest: {row.latest_run_name}
                    </div>
                    {row.badges.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {row.badges.map((badge) => (
                          <span
                            key={badge}
                            className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${badgeClassName(badge)}`}
                          >
                            {badge}
                          </span>
                        ))}
                      </div>
                    )}
                  </td>

                  <td className="px-4 py-3 align-top">
                    <div className="text-sm font-semibold text-zinc-100">
                      {formatPercent(row.accuracy_pct, true)}
                    </div>
                    <div className="mt-1 h-1.5 w-24 overflow-hidden rounded-full bg-zinc-800">
                      <div
                        className="h-full rounded-full bg-emerald-400"
                        style={{ width: `${Math.min(100, Math.max(0, row.accuracy_pct ?? 0))}%` }}
                      />
                    </div>
                    <div className="mt-1 text-[10px] text-zinc-500">
                      {row.accuracy_source ?? "metric"}
                    </div>
                  </td>

                  <td className="px-4 py-3 align-top text-[11px] text-zinc-300">
                    <div>Faithfulness: {formatPercent(row.avg_faithfulness)}</div>
                    <div>Relevance: {formatPercent(row.avg_answer_relevance)}</div>
                    <div>Context Recall: {formatPercent(row.avg_context_recall)}</div>
                  </td>

                  <td className="px-4 py-3 align-top text-[11px] text-zinc-300">
                    <div>MRR: {row.mrr !== null ? row.mrr.toFixed(3) : "—"}</div>
                    <div>Recall@K: {formatPercent(row.recall_at_k)}</div>
                    <div>Citations: {formatPercent(row.citation_coverage_rate)}</div>
                  </td>

                  <td className="px-4 py-3 align-top">
                    <div className="font-semibold text-sky-300">
                      {formatLatencyMs(row.p95_latency_ms)}
                    </div>
                    <div className="mt-0.5 text-[11px] text-zinc-400">
                      avg {formatLatencyMs(row.avg_latency_ms)}
                    </div>
                    {row.avg_ttft_ms !== null && (
                      <div className="text-[10px] text-zinc-500">
                        TTFT {formatLatencyMs(row.avg_ttft_ms)}
                      </div>
                    )}
                  </td>

                  <td className="px-4 py-3 align-top">
                    <div className="font-semibold text-amber-300">
                      {formatCostPer1k(row.cost_per_1k_queries_usd)}
                    </div>
                    <div className="mt-0.5 text-[11px] text-zinc-400">
                      {row.avg_tokens_per_case.toFixed(0)} tok/query
                    </div>
                    <div className="text-[10px] text-zinc-500">
                      {row.cost_source === "measured"
                        ? "Measured usage"
                        : row.cost_source === "estimated"
                          ? "Catalog estimate"
                          : "No pricing data"}
                    </div>
                  </td>

                  <td className="px-4 py-3 align-top text-[11px] text-zinc-300">
                    <div>
                      {row.completed_cases}/{row.total_cases} cases
                    </div>
                    <div className="text-zinc-500">
                      {row.run_count} {row.run_count === 1 ? "run" : "runs"}
                    </div>
                    {row.value_score !== null && (
                      <div className="mt-0.5 text-violet-300">
                        Value {row.value_score.toFixed(1)}
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
