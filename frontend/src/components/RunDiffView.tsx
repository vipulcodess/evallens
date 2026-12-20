"use client";

import { useAuth } from "@clerk/nextjs";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type BenchmarkReportFormat,
  type EvalCaseDiffItem,
  type EvalCaseDiffStatus,
  type EvalDatasetSummary,
  type EvalRunDiffResponse,
  type EvalRunRecord,
  exportEvalRunDiffReport,
  fetchEvalRunDiff,
  listEvalDatasets,
  listEvalRuns,
} from "@/lib/api";
import { triggerFileDownload } from "@/lib/download";

type DiffFilterOption = "all" | EvalCaseDiffStatus;

const METRIC_LABELS: Record<string, string> = {
  judge_overall: "Judge Overall",
  avg_judge_score: "Avg Judge Score",
  faithfulness: "Faithfulness",
  avg_faithfulness: "Faithfulness",
  answer_relevance: "Answer Relevance",
  avg_answer_relevance: "Answer Relevance",
  context_recall: "Context Recall",
  avg_context_recall: "Context Recall",
  mrr: "MRR",
  recall_at_k: "Recall@K",
  recall_at_1: "Recall@1",
  recall_at_3: "Recall@3",
  recall_at_5: "Recall@5",
  recall_at_10: "Recall@10",
  hit_at_k: "Hit@K",
  precision_at_k: "Precision@K",
  completion_rate: "Completion Rate",
  citation_coverage_rate: "Citation Coverage",
  invalid_citation_rate: "Invalid Citation Rate",
  avg_latency_ms: "Avg Latency",
  p95_latency_ms: "p95 Latency",
  total_cost_usd: "Total Cost",
};

const SUMMARY_METRIC_KEYS: readonly string[] = [
  "avg_judge_score",
  "avg_faithfulness",
  "avg_answer_relevance",
  "avg_context_recall",
  "mrr",
  "recall_at_k",
  "citation_coverage_rate",
  "p95_latency_ms",
  "total_cost_usd",
];

function formatMetricLabel(key: string): string {
  return METRIC_LABELS[key] ?? key.replaceAll("_", " ");
}

function formatRunMetricValue(key: string, value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) {
    return "—";
  }
  if (key.endsWith("_ms")) {
    return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
  }
  if (key.includes("cost_usd")) {
    return value === 0 ? "$0.00" : `$${value.toFixed(4)}`;
  }
  if (key === "mrr") {
    return value.toFixed(3);
  }
  return `${(value * 100).toFixed(1)}%`;
}

function formatRunMetricDelta(key: string, delta: number | undefined): string {
  if (delta === undefined || Number.isNaN(delta)) {
    return "—";
  }
  const sign = delta > 0 ? "+" : "";
  if (key.endsWith("_ms")) {
    return Math.abs(delta) >= 1000
      ? `${sign}${(delta / 1000).toFixed(2)} s`
      : `${sign}${Math.round(delta)} ms`;
  }
  if (key.includes("cost_usd")) {
    return `${sign}$${delta.toFixed(4)}`;
  }
  if (key === "mrr") {
    return `${sign}${delta.toFixed(3)}`;
  }
  return `${sign}${(delta * 100).toFixed(1)} pp`;
}

function formatCaseScore(key: string, value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) {
    return "—";
  }
  if (key === "mrr") {
    return value.toFixed(3);
  }
  return `${(value * 100).toFixed(1)}%`;
}

function formatCaseScoreDelta(key: string, delta: number | undefined): string {
  if (delta === undefined || Number.isNaN(delta)) {
    return "—";
  }
  const sign = delta > 0 ? "+" : "";
  if (key === "mrr") {
    return `${sign}${delta.toFixed(3)}`;
  }
  return `${sign}${(delta * 100).toFixed(1)} pp`;
}

function formatLatency(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
}

function formatRunOptionLabel(run: EvalRunRecord): string {
  const shortId = run.id.slice(0, 12);
  const score =
    typeof run.metrics.avg_judge_score === "number"
      ? ` · ${(run.metrics.avg_judge_score * 100).toFixed(1)}%`
      : typeof run.metrics.mrr === "number"
        ? ` · MRR ${run.metrics.mrr.toFixed(2)}`
        : "";
  return `${run.name} (${run.model}${score}) [${shortId}]`;
}

function statusBadgeMeta(status: EvalCaseDiffStatus): {
  label: string;
  badgeClass: string;
  cardClass: string;
} {
  switch (status) {
    case "regressed":
      return {
        label: "Regressed",
        badgeClass: "border-rose-500/50 bg-rose-500/15 text-rose-300",
        cardClass: "border-rose-500/40 bg-rose-950/15",
      };
    case "improved":
      return {
        label: "Improved",
        badgeClass: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
        cardClass: "border-emerald-500/40 bg-emerald-950/15",
      };
    case "mixed":
      return {
        label: "Mixed",
        badgeClass: "border-amber-500/50 bg-amber-500/15 text-amber-300",
        cardClass: "border-amber-500/40 bg-amber-950/15",
      };
    case "added":
      return {
        label: "Added",
        badgeClass: "border-sky-500/50 bg-sky-500/15 text-sky-300",
        cardClass: "border-sky-500/40 bg-sky-950/15",
      };
    case "removed":
      return {
        label: "Removed",
        badgeClass: "border-purple-500/50 bg-purple-500/15 text-purple-300",
        cardClass: "border-purple-500/40 bg-purple-950/15",
      };
    case "unchanged":
    default:
      return {
        label: "Unchanged",
        badgeClass: "border-zinc-700 bg-zinc-800/80 text-zinc-400",
        cardClass: "border-zinc-800 bg-zinc-900/40",
      };
  }
}

function CaseDiffCard({
  item,
  isExpanded,
  onToggleExpand,
}: {
  item: EvalCaseDiffItem;
  isExpanded: boolean;
  onToggleExpand: (caseId: string) => void;
}) {
  const meta = statusBadgeMeta(item.change_status);
  const allMetricKeys = useMemo(() => {
    const ordered = [
      "judge_overall",
      "faithfulness",
      "answer_relevance",
      "context_recall",
      "mrr",
      "recall_at_k",
      "hit_at_k",
    ];
    const present = new Set([
      ...Object.keys(item.base_scores),
      ...Object.keys(item.target_scores),
    ]);
    const extras = [...present].filter((k) => !ordered.includes(k)).sort();
    return [...ordered.filter((k) => present.has(k)), ...extras];
  }, [item.base_scores, item.target_scores]);

  return (
    <article
      data-testid={`case-diff-card-${item.case_id}`}
      className={`rounded-xl border p-4 transition ${meta.cardClass}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${meta.badgeClass}`}
            >
              {meta.label}
            </span>
            <span className="font-mono text-[11px] text-zinc-400">{item.case_id}</span>
            {item.change_reason && (
              <span className="text-[11px] text-zinc-400">· {item.change_reason}</span>
            )}
          </div>
          <h4 className="text-sm font-medium text-zinc-100">{item.question}</h4>
        </div>

        <div className="flex items-center gap-2">
          {item.net_score_delta !== null && (
            <span
              className={`rounded-lg border px-2 py-1 font-mono text-xs font-semibold ${
                item.net_score_delta > 1e-6
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : item.net_score_delta < -1e-6
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                    : "border-zinc-700 bg-zinc-900 text-zinc-400"
              }`}
            >
              {item.net_score_delta > 0 ? "+" : ""}
              {(item.net_score_delta * 100).toFixed(1)} pp net
            </span>
          )}
          <button
            type="button"
            aria-expanded={isExpanded}
            onClick={() => onToggleExpand(item.case_id)}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
          >
            {isExpanded ? "Hide Details" : "Inspect Diff"}
          </button>
        </div>
      </div>

      {/* Per-metric score deltas */}
      {allMetricKeys.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {allMetricKeys.map((key) => {
            const baseVal = item.base_scores[key];
            const targetVal = item.target_scores[key];
            const delta = item.score_deltas[key];
            const isImproved = item.improved_metrics.includes(key);
            const isRegressed = item.regressed_metrics.includes(key);
            const chipClass = isImproved
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : isRegressed
                ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                : "border-zinc-800 bg-zinc-950/70 text-zinc-300";

            return (
              <span
                key={key}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] ${chipClass}`}
              >
                <span className="font-medium text-zinc-400">{formatMetricLabel(key)}:</span>
                <span className="font-mono">
                  {formatCaseScore(key, baseVal)} → {formatCaseScore(key, targetVal)}
                </span>
                {delta !== undefined && Math.abs(delta) > 1e-6 && (
                  <span className="font-mono font-semibold">
                    ({formatCaseScoreDelta(key, delta)})
                  </span>
                )}
              </span>
            );
          })}

          {item.latency_delta_ms !== null && (
            <span className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950/70 px-2 py-1 text-[11px] text-zinc-400">
              <span>Latency:</span>
              <span className="font-mono text-zinc-300">
                {formatLatency(item.base_latency_ms)} → {formatLatency(item.target_latency_ms)}
              </span>
              {Math.abs(item.latency_delta_ms) >= 1 && (
                <span
                  className={`font-mono ${
                    item.latency_delta_ms < 0 ? "text-emerald-300" : "text-amber-300"
                  }`}
                >
                  ({item.latency_delta_ms > 0 ? "+" : ""}
                  {Math.round(item.latency_delta_ms)} ms)
                </span>
              )}
            </span>
          )}
        </div>
      )}

      {/* Expanded answer, expected answer, citations & judge rationale diff */}
      {isExpanded && (
        <div className="mt-4 space-y-3 border-t border-zinc-800/80 pt-3">
          <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
              Expected Golden Answer
            </div>
            <p className="mt-1 whitespace-pre-wrap text-xs text-zinc-200">
              {item.expected_answer}
            </p>
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                  Base Output
                </span>
                <span className="text-[11px] text-zinc-500">
                  {item.base_status ?? "not run"}
                  {item.base_cited_indices.length > 0
                    ? ` · ${item.base_cited_indices.length} citations`
                    : ""}
                </span>
              </div>
              {item.base_error ? (
                <p className="mt-1.5 text-xs text-rose-300">Error: {item.base_error}</p>
              ) : (
                <p className="mt-1.5 whitespace-pre-wrap text-xs text-zinc-300">
                  {item.base_answer ?? "—"}
                </p>
              )}
              {item.base_retrieved_chunk_ids.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {item.base_retrieved_chunk_ids.map((cid) => (
                    <span
                      key={cid}
                      className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400"
                    >
                      {cid}
                    </span>
                  ))}
                </div>
              )}
              {item.base_judge?.faithfulness?.reason && (
                <p className="mt-2 border-t border-zinc-800/80 pt-2 text-[11px] text-zinc-400">
                  <span className="font-medium text-zinc-300">Judge:</span>{" "}
                  {item.base_judge.faithfulness.reason}
                </p>
              )}
            </div>

            <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                  Target Output
                </span>
                <span className="text-[11px] text-zinc-500">
                  {item.target_status ?? "not run"}
                  {item.target_cited_indices.length > 0
                    ? ` · ${item.target_cited_indices.length} citations`
                    : ""}
                </span>
              </div>
              {item.target_error ? (
                <p className="mt-1.5 text-xs text-rose-300">Error: {item.target_error}</p>
              ) : (
                <p className="mt-1.5 whitespace-pre-wrap text-xs text-zinc-200">
                  {item.target_answer ?? "—"}
                </p>
              )}
              {item.target_retrieved_chunk_ids.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {item.target_retrieved_chunk_ids.map((cid) => (
                    <span
                      key={cid}
                      className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400"
                    >
                      {cid}
                    </span>
                  ))}
                </div>
              )}
              {item.target_judge?.faithfulness?.reason && (
                <p className="mt-2 border-t border-zinc-800/80 pt-2 text-[11px] text-zinc-400">
                  <span className="font-medium text-zinc-300">Judge:</span>{" "}
                  {item.target_judge.faithfulness.reason}
                </p>
              )}
            </div>
          </div>
        </div>
      )}
    </article>
  );
}

export function RunDiffView() {
  const { isLoaded, isSignedIn, userId, orgId, getToken } = useAuth();
  const getTokenRef = useRef(getToken);

  const [runs, setRuns] = useState<EvalRunRecord[]>([]);
  const [datasets, setDatasets] = useState<EvalDatasetSummary[]>([]);
  const [datasetFilter, setDatasetFilter] = useState<string>("");
  const [selectedBaseRunId, setSelectedBaseRunId] = useState<string>("");
  const [selectedTargetRunId, setSelectedTargetRunId] = useState<string>("");
  const [primaryMetric, setPrimaryMetric] = useState<string>("");
  const [changeFilter, setChangeFilter] = useState<DiffFilterOption>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [expandedCaseIds, setExpandedCaseIds] = useState<Record<string, boolean>>({});

  const [diff, setDiff] = useState<EvalRunDiffResponse | null>(null);
  const [isLoadingRuns, setIsLoadingRuns] = useState<boolean>(false);
  const [isLoadingDiff, setIsLoadingDiff] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState<number>(0);
  const [exportingFormat, setExportingFormat] = useState<BenchmarkReportFormat | null>(null);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  useEffect(() => {
    getTokenRef.current = getToken;
  }, [getToken]);

  const terminalRuns = useMemo(
    () =>
      runs.filter(
        (r) =>
          (r.status === "completed" || r.status === "failed") &&
          (!datasetFilter || r.dataset_id === datasetFilter)
      ),
    [runs, datasetFilter]
  );

  useEffect(() => {
    if (!isLoaded) {
      return;
    }
    let active = true;

    const loadRuns = async () => {
      setIsLoadingRuns(true);
      setErrorMessage(null);
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const [runsRes, datasetsRes] = await Promise.all([
          listEvalRuns(token),
          listEvalDatasets(token).catch(() => []),
        ]);
        if (!active) {
          return;
        }
        const safeRuns = Array.isArray(runsRes) ? runsRes : [];
        setRuns(safeRuns);
        setDatasets(Array.isArray(datasetsRes) ? datasetsRes : []);
      } catch (err) {
        if (active) {
          setErrorMessage(err instanceof Error ? err.message : "Failed to load eval runs.");
        }
      } finally {
        if (active) {
          setIsLoadingRuns(false);
        }
      }
    };

    void loadRuns();

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, userId, orgId, refreshTick]);

  const { effectiveBaseRunId, effectiveTargetRunId } = useMemo(() => {
    if (terminalRuns.length === 0) {
      return { effectiveBaseRunId: "", effectiveTargetRunId: "" };
    }
    const validIds = new Set(terminalRuns.map((r) => r.id));
    const defaultTarget = terminalRuns[0]!;
    const sameDatasetPeer = terminalRuns.find(
      (r) => r.id !== defaultTarget.id && r.dataset_id && r.dataset_id === defaultTarget.dataset_id
    );
    const defaultBase = sameDatasetPeer ?? terminalRuns[1] ?? defaultTarget;

    return {
      effectiveTargetRunId:
        selectedTargetRunId && validIds.has(selectedTargetRunId)
          ? selectedTargetRunId
          : defaultTarget.id,
      effectiveBaseRunId:
        selectedBaseRunId && validIds.has(selectedBaseRunId)
          ? selectedBaseRunId
          : defaultBase.id,
    };
  }, [terminalRuns, selectedBaseRunId, selectedTargetRunId]);

  useEffect(() => {
    if (!isLoaded || !effectiveBaseRunId || !effectiveTargetRunId) {
      return;
    }
    let active = true;

    const loadDiff = async () => {
      setIsLoadingDiff(true);
      setErrorMessage(null);
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const diffRes = await fetchEvalRunDiff(
          {
            baseRunId: effectiveBaseRunId,
            targetRunId: effectiveTargetRunId,
            primaryMetric: primaryMetric || undefined,
          },
          token
        );
        if (!active) {
          return;
        }
        setDiff(diffRes);
      } catch (err) {
        if (active) {
          setErrorMessage(err instanceof Error ? err.message : "Failed to compute run diff.");
        }
      } finally {
        if (active) {
          setIsLoadingDiff(false);
        }
      }
    };

    void loadDiff();

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, effectiveBaseRunId, effectiveTargetRunId, primaryMetric, refreshTick]);

  const handleSwapRuns = () => {
    if (!effectiveBaseRunId || !effectiveTargetRunId) {
      return;
    }
    setSelectedBaseRunId(effectiveTargetRunId);
    setSelectedTargetRunId(effectiveBaseRunId);
  };

  const toggleExpandCase = useCallback((caseId: string) => {
    setExpandedCaseIds((prev) => ({
      ...prev,
      [caseId]: !prev[caseId],
    }));
  }, []);

  const visibleCases = useMemo(() => {
    if (!diff) {
      return [];
    }
    const q = searchQuery.trim().toLowerCase();
    return diff.cases.filter((item) => {
      if (changeFilter !== "all" && item.change_status !== changeFilter) {
        return false;
      }
      if (!q) {
        return true;
      }
      return (
        item.case_id.toLowerCase().includes(q) ||
        item.question.toLowerCase().includes(q) ||
        (item.base_answer ?? "").toLowerCase().includes(q) ||
        (item.target_answer ?? "").toLowerCase().includes(q)
      );
    });
  }, [diff, changeFilter, searchQuery]);

  const summaryMetrics = useMemo(() => {
    if (!diff) {
      return [];
    }
    const baseKeys = Object.keys(diff.base_run.metrics);
    const targetKeys = Object.keys(diff.target_run.metrics);
    const present = new Set([...baseKeys, ...targetKeys]);
    return SUMMARY_METRIC_KEYS.filter((k) => present.has(k));
  }, [diff]);

  const allExpanded =
    visibleCases.length > 0 && visibleCases.every((item) => Boolean(expandedCaseIds[item.case_id]));

  const toggleExpandAll = () => {
    if (allExpanded) {
      setExpandedCaseIds({});
      return;
    }
    const next: Record<string, boolean> = {};
    for (const item of visibleCases) {
      next[item.case_id] = true;
    }
    setExpandedCaseIds(next);
  };

  const handleExportDiffReport = async (format: BenchmarkReportFormat) => {
    if (!diff || !effectiveBaseRunId || !effectiveTargetRunId) {
      return;
    }
    setExportingFormat(format);
    setErrorMessage(null);
    setExportStatus(null);
    try {
      const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
      const exported = await exportEvalRunDiffReport(
        {
          baseRunId: effectiveBaseRunId,
          targetRunId: effectiveTargetRunId,
          primaryMetric: primaryMetric || undefined,
          changeFilter: changeFilter === "all" ? undefined : changeFilter,
          format,
        },
        token
      );
      triggerFileDownload(exported.content, exported.filename, exported.contentType);
      setExportStatus(`Exported ${exported.filename}`);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to export run diff report."
      );
    } finally {
      setExportingFormat(null);
    }
  };

  return (
    <section
      data-testid="run-diff-view"
      className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-950/70 p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-zinc-800 pb-4">
        <div>
          <h2 className="text-base font-semibold text-zinc-100">Run-to-Run Regression Diff</h2>
          <p className="mt-1 text-xs text-zinc-400">
            Compare any two evaluation runs side by side to isolate improved and regressed test
            cases, score deltas, and answer diffs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {datasets.length > 0 && (
            <label className="flex items-center gap-1.5 text-xs text-zinc-400">
              <span>Dataset</span>
              <select
                aria-label="Filter runs by dataset"
                value={datasetFilter}
                onChange={(e) => setDatasetFilter(e.target.value)}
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
          )}

          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Metric</span>
            <select
              aria-label="Primary diff metric"
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100"
            >
              <option value="">All Score Metrics</option>
              {(diff?.available_metrics ?? []).map((metricKey) => (
                <option key={metricKey} value={metricKey}>
                  {formatMetricLabel(metricKey)}
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            onClick={() => setRefreshTick((prev) => prev + 1)}
            disabled={isLoadingRuns || isLoadingDiff}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
          >
            {isLoadingRuns || isLoadingDiff ? "Loading..." : "Refresh"}
          </button>

          <button
            type="button"
            onClick={() => void handleExportDiffReport("markdown")}
            disabled={!diff || exportingFormat !== null}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {exportingFormat === "markdown" ? "Exporting..." : "Export Markdown"}
          </button>

          <button
            type="button"
            onClick={() => void handleExportDiffReport("json")}
            disabled={!diff || exportingFormat !== null}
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

      {/* Run selectors */}
      {terminalRuns.length === 0 ? (
        <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-10 text-center">
          <p className="text-sm font-medium text-zinc-200">No completed evaluation runs yet</p>
          <p className="mt-1 text-xs text-zinc-400">
            Run at least two evaluations from Model Comparison or the eval runner to inspect
            run-to-run improvements and regressions.
          </p>
        </div>
      ) : (
        <>
          <div className="grid gap-3 rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5 md:grid-cols-[1fr_auto_1fr] md:items-end">
            <label className="block space-y-1 text-xs">
              <span className="font-medium text-zinc-400">Base Run (Before)</span>
              <select
                aria-label="Base run"
                value={effectiveBaseRunId}
                onChange={(e) => setSelectedBaseRunId(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100"
              >
                {terminalRuns.map((run) => (
                  <option key={run.id} value={run.id}>
                    {formatRunOptionLabel(run)}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              onClick={handleSwapRuns}
              aria-label="Swap base and target runs"
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
            >
              ⇄ Swap
            </button>

            <label className="block space-y-1 text-xs">
              <span className="font-medium text-zinc-400">Target Run (After)</span>
              <select
                aria-label="Target run"
                value={effectiveTargetRunId}
                onChange={(e) => setSelectedTargetRunId(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-xs text-zinc-100"
              >
                {terminalRuns.map((run) => (
                  <option key={run.id} value={run.id}>
                    {formatRunOptionLabel(run)}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {diff && (
            <>
              {/* Run-level summary & aggregate deltas */}
              <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="grid gap-3 md:grid-cols-2">
                  <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                      Base: {diff.base_run.name}
                    </div>
                    <div className="mt-1 text-xs text-zinc-200">
                      {diff.base_run.model} · {diff.base_run.completed_cases}/
                      {diff.base_run.total_cases} cases completed
                    </div>
                  </div>
                  <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3">
                    <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                      Target: {diff.target_run.name}
                    </div>
                    <div className="mt-1 text-xs text-zinc-200">
                      {diff.target_run.model} · {diff.target_run.completed_cases}/
                      {diff.target_run.total_cases} cases completed
                    </div>
                  </div>
                </div>

                {summaryMetrics.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {summaryMetrics.map((key) => {
                      const baseVal = diff.base_run.metrics[key];
                      const targetVal = diff.target_run.metrics[key];
                      const delta = diff.metric_deltas[key];
                      const improved = diff.improved_metrics.includes(key);
                      const regressed = diff.regressed_metrics.includes(key);
                      const tone = improved
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                        : regressed
                          ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                          : "border-zinc-800 bg-zinc-950/70 text-zinc-300";

                      return (
                        <div
                          key={key}
                          className={`rounded-lg border px-3 py-1.5 text-xs ${tone}`}
                        >
                          <div className="text-[10px] uppercase tracking-wide text-zinc-400">
                            {formatMetricLabel(key)}
                          </div>
                          <div className="mt-0.5 flex items-baseline gap-1.5 font-mono">
                            <span>
                              {formatRunMetricValue(key, baseVal)} →{" "}
                              {formatRunMetricValue(key, targetVal)}
                            </span>
                            {delta !== undefined && Math.abs(delta) > 1e-6 && (
                              <span className="font-semibold">
                                ({formatRunMetricDelta(key, delta)})
                              </span>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Filter chips + search */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  {(
                    [
                      {
                        key: "all",
                        label: `All (${diff.counts.total_cases})`,
                        activeClass: "border-zinc-500 bg-zinc-800 text-zinc-100",
                      },
                      {
                        key: "regressed",
                        label: `Regressed (${diff.counts.regressed_cases})`,
                        activeClass: "border-rose-500/60 bg-rose-500/20 text-rose-200",
                      },
                      {
                        key: "improved",
                        label: `Improved (${diff.counts.improved_cases})`,
                        activeClass: "border-emerald-500/60 bg-emerald-500/20 text-emerald-200",
                      },
                      {
                        key: "mixed",
                        label: `Mixed (${diff.counts.mixed_cases})`,
                        activeClass: "border-amber-500/60 bg-amber-500/20 text-amber-200",
                      },
                      {
                        key: "unchanged",
                        label: `Unchanged (${diff.counts.unchanged_cases})`,
                        activeClass: "border-zinc-600 bg-zinc-800 text-zinc-200",
                      },
                      ...(diff.counts.added_cases > 0
                        ? [
                            {
                              key: "added" as const,
                              label: `Added (${diff.counts.added_cases})`,
                              activeClass: "border-sky-500/60 bg-sky-500/20 text-sky-200",
                            },
                          ]
                        : []),
                      ...(diff.counts.removed_cases > 0
                        ? [
                            {
                              key: "removed" as const,
                              label: `Removed (${diff.counts.removed_cases})`,
                              activeClass: "border-purple-500/60 bg-purple-500/20 text-purple-200",
                            },
                          ]
                        : []),
                    ] satisfies Array<{
                      key: DiffFilterOption;
                      label: string;
                      activeClass: string;
                    }>
                  ).map((btn) => {
                    const active = changeFilter === btn.key;
                    return (
                      <button
                        key={btn.key}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setChangeFilter(btn.key)}
                        className={
                          active
                            ? `rounded-full border px-3 py-1 text-xs font-medium ${btn.activeClass}`
                            : "rounded-full border border-zinc-800 bg-zinc-900 px-3 py-1 text-xs text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-200"
                        }
                      >
                        {btn.label}
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center gap-2">
                  <input
                    type="search"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter cases by question or ID..."
                    aria-label="Filter diff cases"
                    className="w-56 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500"
                  />
                  {visibleCases.length > 0 && (
                    <button
                      type="button"
                      onClick={toggleExpandAll}
                      className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 transition hover:bg-zinc-800"
                    >
                      {allExpanded ? "Collapse All" : "Expand All"}
                    </button>
                  )}
                </div>
              </div>

              {/* Case diff list */}
              {visibleCases.length === 0 ? (
                <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-8 text-center text-xs text-zinc-400">
                  No test cases match the active diff filter.
                </div>
              ) : (
                <div className="space-y-3">
                  {visibleCases.map((item) => (
                    <CaseDiffCard
                      key={item.case_id}
                      item={item}
                      isExpanded={Boolean(expandedCaseIds[item.case_id])}
                      onToggleExpand={toggleExpandCase}
                    />
                  ))}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
