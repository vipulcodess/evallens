import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";

describe("HomePage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders EvalLens studio heading and capability cards", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ok",
          service: "EvalLens API",
          version: "0.1.0",
          environment: "development",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    render(<HomePage />);

    expect(screen.getByRole("heading", { name: "EvalLens" })).toBeInTheDocument();
    expect(screen.getByText("Hybrid RAG Pipeline")).toBeInTheDocument();
    expect(screen.getByText("Inline Citation Provenance")).toBeInTheDocument();
    expect(screen.getByText("Automated Eval Engine")).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/EvalLens API v0\.1\.0 \(ok\)/)).toBeInTheDocument();
    });
  });

  it("shows offline badge when backend health check fails", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Connection refused"));

    render(<HomePage />);

    await waitFor(() => {
      expect(screen.getByText(/API offline \(Connection refused\)/)).toBeInTheDocument();
    });
  });
});
