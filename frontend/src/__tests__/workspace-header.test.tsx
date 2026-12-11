import { render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { WorkspaceHeader } from "@/components/WorkspaceHeader";

interface MockClerkState {
  isLoaded: boolean;
  isSignedIn: boolean;
  userId: string | null;
  orgId: string | null;
  orgName: string | null;
  token: string | null;
}

const mockState: MockClerkState = {
  isLoaded: true,
  isSignedIn: false,
  userId: null,
  orgId: null,
  orgName: null,
  token: null,
};

vi.mock("@clerk/nextjs", () => ({
  useAuth: () => ({
    isLoaded: mockState.isLoaded,
    isSignedIn: mockState.isSignedIn,
    userId: mockState.userId,
    orgId: mockState.orgId,
    getToken: vi.fn().mockResolvedValue(mockState.token),
  }),
  useOrganization: () => ({
    organization: mockState.orgId ? { id: mockState.orgId, name: mockState.orgName } : null,
  }),
  Show: ({ when, children }: { when: string; children: ReactNode }) => {
    const visible =
      (when === "signed-in" && mockState.isSignedIn) ||
      (when === "signed-out" && !mockState.isSignedIn);
    return visible ? <>{children}</> : null;
  },
  SignInButton: ({ children }: { children: ReactNode }) => <>{children}</>,
  SignUpButton: ({ children }: { children: ReactNode }) => <>{children}</>,
  OrganizationSwitcher: () => <div data-testid="org-switcher">OrgSwitcher</div>,
  UserButton: () => <div data-testid="user-button">UserButton</div>,
}));

describe("WorkspaceHeader", () => {
  beforeEach(() => {
    mockState.isLoaded = true;
    mockState.isSignedIn = false;
    mockState.userId = null;
    mockState.orgId = null;
    mockState.orgName = null;
    mockState.token = null;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders sign-in and sign-up controls when signed out", () => {
    render(<WorkspaceHeader />);

    expect(screen.getByText("Public Preview")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign up" })).toBeInTheDocument();
    expect(screen.queryByTestId("org-switcher")).not.toBeInTheDocument();
  });

  it("syncs personal user scope with /api/auth/me when signed in without an org", async () => {
    mockState.isSignedIn = true;
    mockState.userId = "user_alice";
    mockState.token = "tok_personal";

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          user_id: "user_alice",
          org_id: null,
          org_role: null,
          org_slug: null,
          session_id: "sess_1",
          owner_type: "user",
          owner_id: "user_alice",
          scope_key: "user:user_alice",
          is_authenticated: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    render(<WorkspaceHeader />);

    expect(screen.getByText("Personal Workspace")).toBeInTheDocument();
    expect(screen.getByTestId("org-switcher")).toBeInTheDocument();
    expect(screen.getByTestId("user-button")).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId("backend-scope-key")).toHaveTextContent("user:user_alice");
    });

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [, init] = fetchSpy.mock.calls[0] ?? [];
    const headers = new Headers((init as RequestInit | undefined)?.headers);
    expect(headers.get("Authorization")).toBe("Bearer tok_personal");
  });

  it("syncs organization scope with /api/auth/me when an org is active", async () => {
    mockState.isSignedIn = true;
    mockState.userId = "user_alice";
    mockState.orgId = "org_acme";
    mockState.orgName = "Acme AI";
    mockState.token = "tok_org";

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          user_id: "user_alice",
          org_id: "org_acme",
          org_role: "org:admin",
          org_slug: "acme-ai",
          session_id: "sess_2",
          owner_type: "org",
          owner_id: "org_acme",
          scope_key: "org:org_acme",
          is_authenticated: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    render(<WorkspaceHeader />);

    expect(screen.getByText("Org: Acme AI")).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId("backend-scope-key")).toHaveTextContent("org:org_acme");
    });
  });
});
