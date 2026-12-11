import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchAuthMe, listCorpora, listDocuments, listEvalRuns } from "@/lib/api";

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
});
