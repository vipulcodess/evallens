import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";

vi.mock("@clerk/nextjs", () => ({
  useAuth: () => ({
    isLoaded: true,
    isSignedIn: false,
    userId: null,
    orgId: null,
    getToken: vi.fn().mockResolvedValue(null),
  }),
  useOrganization: () => ({ organization: null }),
  Show: ({ when, children }: { when: string; children: ReactNode }) =>
    when === "signed-out" ? <>{children}</> : null,
  SignInButton: ({ children }: { children: ReactNode }) => <>{children}</>,
  SignUpButton: ({ children }: { children: ReactNode }) => <>{children}</>,
  OrganizationSwitcher: () => <div data-testid="org-switcher" />,
  UserButton: () => <div data-testid="user-button" />,
}));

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
    expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign up" })).toBeInTheDocument();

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

  it("switches between Q&A & Citations and Golden Eval Datasets tabs", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    render(<HomePage />);
    expect(screen.getByTestId("split-pane-workspace")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Golden Eval Datasets" }));
    await waitFor(() => {
      expect(screen.getByTestId("eval-dataset-editor")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("tab", { name: "Model Comparison" }));
    await waitFor(() => {
      expect(screen.getByTestId("model-comparison-matrix")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("tab", { name: "Run Diff" }));
    await waitFor(() => {
      expect(screen.getByTestId("run-diff-view")).toBeInTheDocument();
    });
  });
});
