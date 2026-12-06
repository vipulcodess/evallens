export interface HealthPayload {
  status: string;
  service: string;
  version: string;
  environment: string;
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
