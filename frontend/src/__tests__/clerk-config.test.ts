import { NextRequest } from "next/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { isClerkPublishableKeyValid, isClerkServerConfigured } from "@/lib/clerk-config";

vi.mock("@clerk/nextjs/server", () => ({
  clerkMiddleware: () => vi.fn(() => new Response("clerk-handled", { status: 200 })),
}));

describe("clerk-config and proxy fallback", () => {
  const originalEnv = { ...process.env };

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.resetModules();
  });

  it("rejects empty or placeholder Clerk keys and accepts valid keys", () => {
    expect(isClerkPublishableKeyValid(undefined)).toBe(false);
    expect(isClerkPublishableKeyValid("pk_test_your_publishable_key")).toBe(false);
    expect(isClerkPublishableKeyValid("pk_test_1234567890abcdef1234")).toBe(true);

    process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY = "pk_test_1234567890abcdef1234";
    process.env.CLERK_SECRET_KEY = "sk_test_your_secret_key";
    expect(isClerkServerConfigured()).toBe(false);

    process.env.CLERK_SECRET_KEY = "sk_test_1234567890abcdef1234";
    expect(isClerkServerConfigured()).toBe(true);
  });

  it("passes requests through when Clerk server keys are not configured", async () => {
    delete process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY;
    delete process.env.CLERK_SECRET_KEY;

    const { default: proxy } = await import("@/proxy");
    const response = await proxy(new NextRequest("http://localhost:3000/"), {} as never);
    expect(response?.status).toBe(200);
    expect(response?.headers.get("x-middleware-next")).toBe("1");
  });

  it("delegates to clerkMiddleware when valid Clerk keys are configured", async () => {
    process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY = "pk_live_1234567890abcdef1234";
    process.env.CLERK_SECRET_KEY = "sk_live_1234567890abcdef1234";

    const { default: proxy } = await import("@/proxy");
    const response = await proxy(new NextRequest("http://localhost:3000/"), {} as never);
    expect(response?.status).toBe(200);
    expect(await response?.text()).toBe("clerk-handled");
  });
});
