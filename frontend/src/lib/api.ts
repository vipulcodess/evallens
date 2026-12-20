export interface HealthPayload {
  status: string;
  service: string;
  version: string;
  environment: string;
}

export interface AuthContextPayload {
  user_id: string;
  org_id: string | null;
  org_role: string | null;
  org_slug: string | null;
  session_id: string | null;
  owner_type: "user" | "org";
  owner_id: string;
  scope_key: string;
  is_authenticated: boolean;
}

export interface CorpusSummary {
  id: string;
  name: string;
  description: string;
  scope_key: string;
  created_by: string;
  org_id: string | null;
  document_count: number;
  chunk_count: number;
  created_at: string;
}

export type DocumentFormat = "pdf" | "markdown" | "txt";

export interface DocumentMetadata {
  filename: string;
  format: DocumentFormat;
  size_bytes: number;
  content_hash?: string;
  word_count: number;
  char_count: number;
  page_count?: number | null;
  title?: string | null;
  author?: string | null;
  headings?: string[];
  created_at?: string;
}

export interface ChunkMetadata {
  document_id: string;
  filename: string;
  format: DocumentFormat;
  chunk_index: number;
  char_start: number;
  char_end: number;
  token_count: number;
  page_number: number | null;
  section_heading: string | null;
  title?: string | null;
  author?: string | null;
}

export interface DocumentChunk {
  id: string;
  document_id: string;
  content: string;
  metadata: ChunkMetadata;
}

export interface DocumentSummary {
  id: string;
  corpus_id: string;
  scope_key: string;
  created_by: string | null;
  org_id: string | null;
  chunk_count: number;
  metadata: DocumentMetadata;
}

export interface DocumentDetailResponse {
  id: string;
  corpus_id: string;
  scope_key: string;
  created_by: string | null;
  org_id: string | null;
  raw_text: string;
  chunk_count: number;
  metadata: DocumentMetadata;
  chunks: DocumentChunk[];
}

export interface IngestDocumentResponse {
  id: string;
  corpus_id: string;
  scope_key: string;
  created_by: string | null;
  org_id: string | null;
  chunk_count: number;
  metadata: DocumentMetadata;
  chunks: DocumentChunk[];
}

export interface CitationSource {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  content: string;
  char_start: number;
  char_end: number;
  page_number: number | null;
  section_heading: string | null;
  rrf_score: number;
  rerank_score: number | null;
  dense_score: number | null;
  bm25_score: number | null;
}

export interface CitationSpan {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  start_char: number;
  end_char: number;
  marker: string;
}

export interface QueryUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  latency_ms: number;
}

export interface SourcesEvent {
  query: string;
  corpus_id: string | null;
  reranked: boolean;
  reranker_model: string | null;
  sources: CitationSource[];
}

export interface TokenEvent {
  delta: string;
}

export interface CitationsEvent {
  answer: string;
  citations: CitationSpan[];
  cited_indices: number[];
  invalid_indices: number[];
}

export interface DoneEvent {
  model: string;
  provider: string;
  usage: QueryUsage;
}

export interface ErrorEvent {
  code: string;
  message: string;
}

export interface QueryRequestPayload {
  query: string;
  corpus_id?: string | null;
  model?: string | null;
  top_k?: number;
  rerank?: boolean;
}

export type EvalRunStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface EvalRunRecord {
  id: string;
  name: string;
  corpus_id: string;
  dataset_id: string | null;
  model: string;
  provider?: string | null;
  status: EvalRunStatus;
  scope_key: string;
  created_by: string;
  org_id: string | null;
  total_cases?: number;
  completed_cases?: number;
  failed_cases?: number;
  metrics: Record<string, number>;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface EvalRunHistoryPoint {
  run_id: string;
  name: string;
  corpus_id: string;
  dataset_id: string | null;
  model: string;
  provider: string | null;
  status: EvalRunStatus;
  total_cases: number;
  completed_cases: number;
  failed_cases: number;
  metrics: Record<string, number>;
  metric_deltas: Record<string, number>;
  regressed_metrics: string[];
  improved_metrics: string[];
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface EvalRunHistoryResponse {
  dataset_id: string | null;
  corpus_id: string | null;
  model: string | null;
  total_runs: number;
  runs: EvalRunHistoryPoint[];
  latest_run_id: string | null;
  previous_run_id: string | null;
  regressed_cases_count: number;
  improved_cases_count: number;
}

export interface EvalCaseHistoryEntry {
  run_id: string;
  run_name: string;
  dataset_id: string | null;
  corpus_id: string;
  model: string;
  status: "completed" | "failed";
  scores: Record<string, number>;
  score_deltas: Record<string, number>;
  regressed_metrics: string[];
  improved_metrics: string[];
  latency_ms: number;
  total_tokens: number;
  cost_usd: number | null;
  recorded_at: string;
}

export interface EvalCaseHistoryResponse {
  case_id: string;
  question: string | null;
  total_entries: number;
  entries: EvalCaseHistoryEntry[];
}

export type ComparisonAggregation = "latest" | "average";

export type ComparisonSortBy = "accuracy" | "p95_latency" | "cost_per_1k" | "value";

export type CostSource = "measured" | "estimated" | "unavailable";

export interface OpenRouterModelCatalogEntry {
  model: string;
  label: string;
  provider_family: string;
  prompt_cost_per_1m_usd: number;
  completion_cost_per_1m_usd: number;
  context_window: number | null;
}

export interface ModelComparisonRow {
  model: string;
  provider: string | null;
  run_count: number;
  run_ids: string[];
  latest_run_id: string;
  latest_run_name: string;
  latest_run_at: string;
  dataset_id: string | null;
  corpus_id: string | null;
  total_cases: number;
  completed_cases: number;
  failed_cases: number;
  completion_rate: number;
  accuracy_score: number | null;
  accuracy_pct: number | null;
  accuracy_source: string | null;
  avg_faithfulness: number | null;
  avg_answer_relevance: number | null;
  avg_context_recall: number | null;
  mrr: number | null;
  recall_at_k: number | null;
  citation_coverage_rate: number | null;
  invalid_citation_rate: number | null;
  avg_latency_ms: number;
  p95_latency_ms: number;
  avg_ttft_ms: number | null;
  avg_prompt_tokens: number;
  avg_completion_tokens: number;
  avg_tokens_per_case: number;
  total_cost_usd: number | null;
  avg_cost_per_query_usd: number | null;
  cost_per_1k_queries_usd: number | null;
  cost_source: CostSource;
  value_score: number | null;
  is_pareto_optimal: boolean;
  badges: string[];
}

export interface ModelComparisonSummary {
  total_models: number;
  total_runs_analyzed: number;
  best_accuracy_model: string | null;
  fastest_p95_model: string | null;
  lowest_cost_model: string | null;
  best_value_model: string | null;
  pareto_optimal_models: string[];
}

export interface ModelComparisonMatrixResponse {
  dataset_id: string | null;
  corpus_id: string | null;
  aggregation: ComparisonAggregation;
  sort_by: ComparisonSortBy;
  models: ModelComparisonRow[];
  summary: ModelComparisonSummary;
  catalog_models: OpenRouterModelCatalogEntry[];
}

export interface ModelBenchmarkExecutePayload {
  dataset_id: string;
  models: string[];
  corpus_id?: string | null;
  name_prefix?: string | null;
  config?: {
    top_k?: number;
    rerank?: boolean;
    judge_enabled?: boolean;
    judge_model?: string | null;
    max_concurrency?: number;
  };
  wait?: boolean;
}

export interface ModelBenchmarkExecuteResponse {
  dataset_id: string;
  models: string[];
  runs: EvalRunRecord[];
  comparison: ModelComparisonMatrixResponse | null;
}

export type EvalCaseDiffStatus =
  | "improved"
  | "regressed"
  | "mixed"
  | "unchanged"
  | "added"
  | "removed";

export interface EvalRunDiffSummaryMeta {
  run_id: string;
  name: string;
  corpus_id: string;
  dataset_id: string | null;
  model: string;
  provider: string | null;
  status: EvalRunStatus;
  total_cases: number;
  completed_cases: number;
  failed_cases: number;
  metrics: Record<string, number>;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface JudgeMetricDetail {
  score: number;
  reason: string;
  supported_claims?: number | null;
  total_claims?: number | null;
}

export interface EvalCaseJudgeResult {
  judge_provider: string;
  judge_model: string;
  faithfulness?: JudgeMetricDetail | null;
  answer_relevance?: JudgeMetricDetail | null;
  context_recall?: JudgeMetricDetail | null;
  overall_score?: number | null;
  judge_latency_ms: number;
  judge_tokens: number;
  judge_cost_usd?: number | null;
  error?: string | null;
}

export interface EvalCaseRetrievalResult {
  k: number;
  mrr: number;
  recall_at_k: number;
  recall_at_1: number;
  recall_at_3?: number | null;
  recall_at_5?: number | null;
  recall_at_10?: number | null;
  hit_at_k: number;
  precision_at_k: number;
  first_hit_rank?: number | null;
  matched_chunk_ids: string[];
  missed_chunk_ids: string[];
  expected_count: number;
  retrieved_count: number;
}

export interface EvalCaseDiffItem {
  case_id: string;
  question: string;
  expected_answer: string;
  change_status: EvalCaseDiffStatus;
  change_reason: string;
  base_status: "completed" | "failed" | null;
  target_status: "completed" | "failed" | null;
  base_answer: string | null;
  target_answer: string | null;
  base_error: string | null;
  target_error: string | null;
  base_scores: Record<string, number>;
  target_scores: Record<string, number>;
  score_deltas: Record<string, number>;
  net_score_delta: number | null;
  improved_metrics: string[];
  regressed_metrics: string[];
  base_latency_ms: number | null;
  target_latency_ms: number | null;
  latency_delta_ms: number | null;
  base_tokens: number | null;
  target_tokens: number | null;
  tokens_delta: number | null;
  base_cost_usd: number | null;
  target_cost_usd: number | null;
  cost_delta_usd: number | null;
  base_cited_indices: number[];
  target_cited_indices: number[];
  base_retrieved_chunk_ids: string[];
  target_retrieved_chunk_ids: string[];
  base_judge?: EvalCaseJudgeResult | null;
  target_judge?: EvalCaseJudgeResult | null;
  base_retrieval?: EvalCaseRetrievalResult | null;
  target_retrieval?: EvalCaseRetrievalResult | null;
}

export interface EvalRunDiffCounts {
  total_cases: number;
  matched_cases: number;
  improved_cases: number;
  regressed_cases: number;
  mixed_cases: number;
  unchanged_cases: number;
  added_cases: number;
  removed_cases: number;
}

export interface EvalRunDiffResponse {
  base_run: EvalRunDiffSummaryMeta;
  target_run: EvalRunDiffSummaryMeta;
  primary_metric: string | null;
  available_metrics: string[];
  metric_deltas: Record<string, number>;
  improved_metrics: string[];
  regressed_metrics: string[];
  counts: EvalRunDiffCounts;
  cases: EvalCaseDiffItem[];
}

export interface GoldenEvalCaseInput {
  id?: string | null;
  question: string;
  expected_answer: string;
  expected_source_chunk_ids: string[];
  tags?: string[];
  notes?: string;
}

export interface GoldenEvalCase {
  id: string;
  question: string;
  expected_answer: string;
  expected_source_chunk_ids: string[];
  tags: string[];
  notes: string;
}

export interface EvalDatasetSummary {
  id: string;
  name: string;
  description: string;
  corpus_id: string;
  case_count: number;
  scope_key: string;
  created_by: string;
  org_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface EvalDatasetRecord extends EvalDatasetSummary {
  cases: GoldenEvalCase[];
}

export interface EvalDatasetCreatePayload {
  id?: string | null;
  name: string;
  description?: string;
  corpus_id?: string;
  cases: GoldenEvalCaseInput[];
}

export interface EvalDatasetUpdatePayload {
  name?: string;
  description?: string;
  corpus_id?: string;
  cases?: GoldenEvalCaseInput[];
}

const DEFAULT_API_BASE_URL = "http://localhost:8000";

export function getApiBaseUrl(): string {
  return process.env.NEXT_PUBLIC_API_URL ?? DEFAULT_API_BASE_URL;
}

export async function fetchBackendHealth(
  baseUrl: string = getApiBaseUrl()
): Promise<HealthPayload> {
  const response = await fetch(`${baseUrl}/api/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }

  return (await response.json()) as HealthPayload;
}

function buildHeaders(
  token: string | null | undefined,
  initHeaders?: HeadersInit,
  accept: string = "application/json"
): Headers {
  if (typeof token === "string" && !token.trim()) {
    throw new Error("Missing Clerk session token");
  }

  const headers = new Headers(initHeaders);
  headers.set("Accept", accept);
  if (typeof token === "string") {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return headers;
}

async function extractErrorDetail(response: Response): Promise<string> {
  let detail = `Request failed with status ${response.status}`;
  try {
    const errorBody = (await response.json()) as { detail?: string };
    if (typeof errorBody.detail === "string" && errorBody.detail.trim()) {
      detail = errorBody.detail;
    }
  } catch {
    // Fall back to HTTP status message if error body is non-JSON.
  }
  return detail;
}

async function authenticatedFetch<T>(
  path: string,
  token: string | null | undefined,
  init: RequestInit = {},
  baseUrl: string = getApiBaseUrl()
): Promise<T> {
  const headers = buildHeaders(token, init.headers);

  const response = await fetch(`${baseUrl}${path}`, {
    ...init,
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }

  return (await response.json()) as T;
}

export async function fetchAuthMe(
  token: string,
  baseUrl: string = getApiBaseUrl()
): Promise<AuthContextPayload> {
  return authenticatedFetch<AuthContextPayload>("/api/auth/me", token, { method: "GET" }, baseUrl);
}

export async function listCorpora(
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<CorpusSummary[]> {
  return authenticatedFetch<CorpusSummary[]>("/api/corpora", token, { method: "GET" }, baseUrl);
}

export async function createCorpus(
  payload: { name: string; description?: string; id?: string },
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<CorpusSummary> {
  return authenticatedFetch<CorpusSummary>(
    "/api/corpora",
    token,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    baseUrl
  );
}

export async function listDocuments(
  token: string | null = null,
  corpusId?: string,
  baseUrl: string = getApiBaseUrl()
): Promise<DocumentSummary[]> {
  const query = corpusId ? `?corpus_id=${encodeURIComponent(corpusId)}` : "";
  return authenticatedFetch<DocumentSummary[]>(
    `/api/documents${query}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function getDocument(
  documentId: string,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<DocumentDetailResponse> {
  return authenticatedFetch<DocumentDetailResponse>(
    `/api/documents/${encodeURIComponent(documentId)}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function ingestDocument(
  file: File,
  options: { corpusId?: string; chunkSize?: number; chunkOverlap?: number } = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<IngestDocumentResponse> {
  const formData = new FormData();
  formData.append("file", file);
  if (options.corpusId) {
    formData.append("corpus_id", options.corpusId);
  }
  if (typeof options.chunkSize === "number") {
    formData.append("chunk_size", String(options.chunkSize));
  }
  if (typeof options.chunkOverlap === "number") {
    formData.append("chunk_overlap", String(options.chunkOverlap));
  }

  return authenticatedFetch<IngestDocumentResponse>(
    "/api/documents/ingest",
    token,
    { method: "POST", body: formData },
    baseUrl
  );
}

export async function deleteDocument(
  documentId: string,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<void> {
  const headers = buildHeaders(token);
  const response = await fetch(`${baseUrl}/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }
}

export async function listEvalRuns(
  token: string | null = null,
  corpusId?: string,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalRunRecord[]> {
  const query = corpusId ? `?corpus_id=${encodeURIComponent(corpusId)}` : "";
  return authenticatedFetch<EvalRunRecord[]>(
    `/api/eval-runs${query}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function getEvalRun(
  runId: string,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalRunRecord> {
  return authenticatedFetch<EvalRunRecord>(
    `/api/eval-runs/${encodeURIComponent(runId)}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export interface EvalRunDiffParams {
  baseRunId: string;
  targetRunId: string;
  primaryMetric?: string;
  changeFilter?: EvalCaseDiffStatus;
}

export async function fetchEvalRunDiff(
  params: EvalRunDiffParams,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalRunDiffResponse> {
  const search = new URLSearchParams();
  search.set("base_run_id", params.baseRunId);
  search.set("target_run_id", params.targetRunId);
  if (params.primaryMetric) {
    search.set("primary_metric", params.primaryMetric);
  }
  if (params.changeFilter) {
    search.set("change_filter", params.changeFilter);
  }
  return authenticatedFetch<EvalRunDiffResponse>(
    `/api/eval-runs/diff?${search.toString()}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export interface ModelComparisonParams {
  datasetId?: string;
  corpusId?: string;
  models?: string[];
  runIds?: string[];
  aggregation?: ComparisonAggregation;
  sortBy?: ComparisonSortBy;
}

export async function fetchModelComparison(
  params: ModelComparisonParams = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<ModelComparisonMatrixResponse> {
  const search = new URLSearchParams();
  if (params.datasetId) search.set("dataset_id", params.datasetId);
  if (params.corpusId) search.set("corpus_id", params.corpusId);
  if (params.models && params.models.length > 0) {
    for (const model of params.models) {
      search.append("models", model);
    }
  }
  if (params.runIds && params.runIds.length > 0) {
    for (const runId of params.runIds) {
      search.append("run_ids", runId);
    }
  }
  if (params.aggregation) search.set("aggregation", params.aggregation);
  if (params.sortBy) search.set("sort_by", params.sortBy);
  const query = search.toString();
  return authenticatedFetch<ModelComparisonMatrixResponse>(
    `/api/eval-runs/compare${query ? `?${query}` : ""}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export type BenchmarkReportFormat = "markdown" | "json";

export interface BenchmarkReportExport {
  content: string;
  filename: string;
  contentType: string;
}

export interface ModelComparisonExportParams extends ModelComparisonParams {
  format?: BenchmarkReportFormat;
  title?: string;
  includeCases?: boolean;
}

export interface EvalRunReportParams {
  format?: BenchmarkReportFormat;
  title?: string;
  includeCases?: boolean;
}

export interface EvalRunDiffExportParams extends EvalRunDiffParams {
  format?: BenchmarkReportFormat;
  title?: string;
}

function parseDownloadFilename(
  contentDisposition: string | null,
  fallbackFilename: string
): string {
  if (!contentDisposition) {
    return fallbackFilename;
  }
  const quotedMatch = contentDisposition.match(/filename="([^"]+)"/i);
  if (quotedMatch?.[1]) {
    return quotedMatch[1];
  }
  const bareMatch = contentDisposition.match(/filename=([^;\s]+)/i);
  if (bareMatch?.[1]) {
    return bareMatch[1];
  }
  return fallbackFilename;
}

async function authenticatedReportFetch(
  path: string,
  token: string | null | undefined,
  format: BenchmarkReportFormat,
  fallbackFilename: string,
  baseUrl: string = getApiBaseUrl()
): Promise<BenchmarkReportExport> {
  const accept =
    format === "json" ? "application/json" : "text/markdown, text/plain;q=0.9";
  const headers = buildHeaders(token, undefined, accept);
  const response = await fetch(`${baseUrl}${path}`, {
    method: "GET",
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }

  const content = await response.text();
  const contentType =
    response.headers.get("Content-Type") ??
    (format === "json" ? "application/json" : "text/markdown; charset=utf-8");
  const filename = parseDownloadFilename(
    response.headers.get("Content-Disposition"),
    fallbackFilename
  );
  return { content, filename, contentType };
}

export async function exportModelComparisonReport(
  params: ModelComparisonExportParams = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<BenchmarkReportExport> {
  const format: BenchmarkReportFormat = params.format ?? "markdown";
  const search = new URLSearchParams();
  search.set("format", format);
  search.set("download", "true");
  if (params.datasetId) search.set("dataset_id", params.datasetId);
  if (params.corpusId) search.set("corpus_id", params.corpusId);
  if (params.models && params.models.length > 0) {
    for (const model of params.models) {
      search.append("models", model);
    }
  }
  if (params.runIds && params.runIds.length > 0) {
    for (const runId of params.runIds) {
      search.append("run_ids", runId);
    }
  }
  if (params.aggregation) search.set("aggregation", params.aggregation);
  if (params.sortBy) search.set("sort_by", params.sortBy);
  if (params.title) search.set("title", params.title);
  if (params.includeCases) search.set("include_cases", "true");

  const ext = format === "json" ? "json" : "md";
  return authenticatedReportFetch(
    `/api/eval-runs/compare/report?${search.toString()}`,
    token,
    format,
    `evallens-model-comparison-report.${ext}`,
    baseUrl
  );
}

export async function exportEvalRunReport(
  runId: string,
  params: EvalRunReportParams = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<BenchmarkReportExport> {
  const format: BenchmarkReportFormat = params.format ?? "markdown";
  const search = new URLSearchParams();
  search.set("format", format);
  search.set("download", "true");
  if (params.title) search.set("title", params.title);
  if (params.includeCases !== undefined) {
    search.set("include_cases", params.includeCases ? "true" : "false");
  }

  const ext = format === "json" ? "json" : "md";
  return authenticatedReportFetch(
    `/api/eval-runs/${encodeURIComponent(runId)}/report?${search.toString()}`,
    token,
    format,
    `evallens-run-report.${ext}`,
    baseUrl
  );
}

export async function exportEvalRunDiffReport(
  params: EvalRunDiffExportParams,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<BenchmarkReportExport> {
  const format: BenchmarkReportFormat = params.format ?? "markdown";
  const search = new URLSearchParams();
  search.set("base_run_id", params.baseRunId);
  search.set("target_run_id", params.targetRunId);
  search.set("format", format);
  search.set("download", "true");
  if (params.primaryMetric) search.set("primary_metric", params.primaryMetric);
  if (params.changeFilter) search.set("change_filter", params.changeFilter);
  if (params.title) search.set("title", params.title);

  const ext = format === "json" ? "json" : "md";
  return authenticatedReportFetch(
    `/api/eval-runs/diff/report?${search.toString()}`,
    token,
    format,
    `evallens-run-diff-report.${ext}`,
    baseUrl
  );
}

export async function executeModelBenchmark(
  payload: ModelBenchmarkExecutePayload,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<ModelBenchmarkExecuteResponse> {
  return authenticatedFetch<ModelBenchmarkExecuteResponse>(
    "/api/eval-runs/compare/execute",
    token,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    baseUrl
  );
}

export interface EvalRunHistoryParams {
  datasetId?: string;
  corpusId?: string;
  model?: string;
  status?: EvalRunStatus;
  includeIncomplete?: boolean;
  limit?: number;
}

export async function fetchEvalRunHistory(
  params: EvalRunHistoryParams = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalRunHistoryResponse> {
  const search = new URLSearchParams();
  if (params.datasetId) search.set("dataset_id", params.datasetId);
  if (params.corpusId) search.set("corpus_id", params.corpusId);
  if (params.model) search.set("model", params.model);
  if (params.status) search.set("status", params.status);
  if (params.includeIncomplete) search.set("include_incomplete", "true");
  if (params.limit !== undefined) search.set("limit", String(params.limit));
  const query = search.toString();
  return authenticatedFetch<EvalRunHistoryResponse>(
    `/api/eval-runs/history${query ? `?${query}` : ""}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export interface EvalCaseHistoryParams {
  datasetId?: string;
  corpusId?: string;
  model?: string;
  metric?: string;
  limit?: number;
}

export async function fetchEvalCaseHistory(
  caseId: string,
  params: EvalCaseHistoryParams = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalCaseHistoryResponse> {
  const search = new URLSearchParams();
  if (params.datasetId) search.set("dataset_id", params.datasetId);
  if (params.corpusId) search.set("corpus_id", params.corpusId);
  if (params.model) search.set("model", params.model);
  if (params.metric) search.set("metric", params.metric);
  if (params.limit !== undefined) search.set("limit", String(params.limit));
  const query = search.toString();
  return authenticatedFetch<EvalCaseHistoryResponse>(
    `/api/eval-runs/cases/${encodeURIComponent(caseId)}/history${query ? `?${query}` : ""}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function listEvalDatasets(
  token: string | null = null,
  corpusId?: string,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalDatasetSummary[]> {
  const query = corpusId ? `?corpus_id=${encodeURIComponent(corpusId)}` : "";
  return authenticatedFetch<EvalDatasetSummary[]>(
    `/api/eval-datasets${query}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function getEvalDataset(
  datasetId: string,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalDatasetRecord> {
  return authenticatedFetch<EvalDatasetRecord>(
    `/api/eval-datasets/${encodeURIComponent(datasetId)}`,
    token,
    { method: "GET" },
    baseUrl
  );
}

export async function createEvalDataset(
  payload: EvalDatasetCreatePayload,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalDatasetRecord> {
  return authenticatedFetch<EvalDatasetRecord>(
    "/api/eval-datasets",
    token,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    baseUrl
  );
}

export async function updateEvalDataset(
  datasetId: string,
  payload: EvalDatasetUpdatePayload,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalDatasetRecord> {
  return authenticatedFetch<EvalDatasetRecord>(
    `/api/eval-datasets/${encodeURIComponent(datasetId)}`,
    token,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    baseUrl
  );
}

export async function importEvalDataset(
  file: File,
  options: { name?: string; description?: string; corpusId?: string } = {},
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<EvalDatasetRecord> {
  const formData = new FormData();
  formData.append("file", file);
  if (options.name) {
    formData.append("name", options.name);
  }
  if (options.description) {
    formData.append("description", options.description);
  }
  if (options.corpusId) {
    formData.append("corpus_id", options.corpusId);
  }

  return authenticatedFetch<EvalDatasetRecord>(
    "/api/eval-datasets/import",
    token,
    { method: "POST", body: formData },
    baseUrl
  );
}

export async function deleteEvalDataset(
  datasetId: string,
  token: string | null = null,
  baseUrl: string = getApiBaseUrl()
): Promise<void> {
  const headers = buildHeaders(token);
  const response = await fetch(`${baseUrl}/api/eval-datasets/${encodeURIComponent(datasetId)}`, {
    method: "DELETE",
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }
}

export interface StreamQueryCallbacks {
  onSources?: (event: SourcesEvent) => void;
  onToken?: (event: TokenEvent) => void;
  onCitations?: (event: CitationsEvent) => void;
  onDone?: (event: DoneEvent) => void;
  onError?: (event: ErrorEvent) => void;
}

export interface StreamQueryResult {
  sources: SourcesEvent | null;
  answer: string;
  citations: CitationsEvent | null;
  done: DoneEvent | null;
}

function parseSseBlock(rawBlock: string): { event: string; data: string } | null {
  const lines = rawBlock.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  return { event: eventName, data: dataLines.join("\n") };
}

export async function streamQuery(
  payload: QueryRequestPayload,
  callbacks: StreamQueryCallbacks = {},
  options: {
    token?: string | null;
    baseUrl?: string;
    signal?: AbortSignal;
  } = {}
): Promise<StreamQueryResult> {
  const baseUrl = options.baseUrl ?? getApiBaseUrl();
  const headers = buildHeaders(
    options.token,
    { "Content-Type": "application/json" },
    "text/event-stream"
  );

  const response = await fetch(`${baseUrl}/api/query`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
    signal: options.signal,
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await extractErrorDetail(response));
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let sources: SourcesEvent | null = null;
  let answer = "";
  let citations: CitationsEvent | null = null;
  let done: DoneEvent | null = null;

  const dispatchFrame = (rawBlock: string) => {
    const parsed = parseSseBlock(rawBlock);
    if (!parsed) {
      return;
    }

    const payloadJson = JSON.parse(parsed.data) as unknown;
    switch (parsed.event) {
      case "sources": {
        sources = payloadJson as SourcesEvent;
        callbacks.onSources?.(sources);
        break;
      }
      case "token": {
        const tokenEvent = payloadJson as TokenEvent;
        answer += tokenEvent.delta;
        callbacks.onToken?.(tokenEvent);
        break;
      }
      case "citations": {
        citations = payloadJson as CitationsEvent;
        answer = citations.answer;
        callbacks.onCitations?.(citations);
        break;
      }
      case "done": {
        done = payloadJson as DoneEvent;
        callbacks.onDone?.(done);
        break;
      }
      case "error": {
        const errorEvent = payloadJson as ErrorEvent;
        callbacks.onError?.(errorEvent);
        throw new Error(errorEvent.message || "Query stream failed");
      }
      default:
        break;
    }
  };

  while (true) {
    const { value, done: streamDone } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !streamDone });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        if (block.trim()) {
          dispatchFrame(block);
        }
      }
    }

    if (streamDone) {
      buffer += decoder.decode();
      if (buffer.trim()) {
        dispatchFrame(buffer);
      }
      break;
    }
  }

  return { sources, answer, citations, done };
}
