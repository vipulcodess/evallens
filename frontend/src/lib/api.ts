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

export interface DocumentSummary {
  id: string;
  corpus_id: string;
  scope_key: string;
  created_by: string | null;
  org_id: string | null;
  chunk_count: number;
  metadata: {
    filename: string;
    format: "pdf" | "markdown" | "txt";
    size_bytes: number;
    word_count: number;
    char_count: number;
    title?: string | null;
  };
}

export interface EvalRunRecord {
  id: string;
  name: string;
  corpus_id: string;
  dataset_id: string | null;
  model: string;
  status: "queued" | "running" | "completed" | "failed";
  scope_key: string;
  created_by: string;
  org_id: string | null;
  metrics: Record<string, number>;
  created_at: string;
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

async function authenticatedFetch<T>(
  path: string,
  token: string,
  init: RequestInit = {},
  baseUrl: string = getApiBaseUrl()
): Promise<T> {
  if (!token.trim()) {
    throw new Error("Missing Clerk session token");
  }

  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  headers.set("Authorization", `Bearer ${token}`);

  const response = await fetch(`${baseUrl}${path}`, {
    ...init,
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const errorBody = (await response.json()) as { detail?: string };
      if (typeof errorBody.detail === "string" && errorBody.detail.trim()) {
        detail = errorBody.detail;
      }
    } catch {
      // Fall back to HTTP status message if error body is non-JSON.
    }
    throw new Error(detail);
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
  token: string,
  baseUrl: string = getApiBaseUrl()
): Promise<CorpusSummary[]> {
  return authenticatedFetch<CorpusSummary[]>("/api/corpora", token, { method: "GET" }, baseUrl);
}

export async function listDocuments(
  token: string,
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

export async function listEvalRuns(
  token: string,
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
