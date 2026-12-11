"use client";

import {
  OrganizationSwitcher,
  Show,
  SignInButton,
  SignUpButton,
  UserButton,
  useAuth,
  useOrganization,
} from "@clerk/nextjs";
import { useEffect, useRef, useState } from "react";
import { fetchAuthMe, type AuthContextPayload } from "@/lib/api";

export function WorkspaceHeader() {
  const { isLoaded, isSignedIn, userId, orgId, getToken } = useAuth();
  const { organization } = useOrganization();
  const [backendScope, setBackendScope] = useState<AuthContextPayload | null>(null);
  const getTokenRef = useRef(getToken);

  useEffect(() => {
    getTokenRef.current = getToken;
  }, [getToken]);

  useEffect(() => {
    if (!isLoaded || !isSignedIn) {
      return;
    }

    let active = true;
    getTokenRef
      .current()
      .then((token) => {
        if (!token) {
          return null;
        }
        return fetchAuthMe(token);
      })
      .then((payload) => {
        if (active && payload) {
          setBackendScope(payload);
        }
      })
      .catch(() => {
        if (active) {
          setBackendScope(null);
        }
      });

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, userId, orgId]);

  const activeScopeLabel =
    isSignedIn && organization
      ? `Org: ${organization.name}`
      : isSignedIn
        ? "Personal Workspace"
        : "Public Preview";

  const activeScopeKey = isSignedIn ? backendScope?.scope_key : undefined;

  return (
    <header className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-800/80 pb-5">
      <div className="flex items-center gap-3">
        <span className="text-sm font-semibold tracking-tight text-zinc-100">EvalLens Studio</span>
        <span className="rounded-full border border-zinc-800 bg-zinc-900 px-2.5 py-0.5 text-xs text-zinc-300">
          {activeScopeLabel}
        </span>
        {activeScopeKey ? (
          <span
            data-testid="backend-scope-key"
            className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 font-mono text-xs text-indigo-300"
          >
            {activeScopeKey}
          </span>
        ) : null}
      </div>

      <div className="flex items-center gap-3">
        <Show when="signed-out">
          <SignInButton mode="modal">
            <button
              type="button"
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800"
            >
              Sign in
            </button>
          </SignInButton>
          <SignUpButton mode="modal">
            <button
              type="button"
              className="rounded-lg bg-zinc-100 px-3 py-1.5 text-xs font-medium text-zinc-950 transition hover:bg-white"
            >
              Sign up
            </button>
          </SignUpButton>
        </Show>

        <Show when="signed-in">
          <OrganizationSwitcher
            hidePersonal={false}
            afterCreateOrganizationUrl="/"
            afterSelectOrganizationUrl="/"
            afterSelectPersonalUrl="/"
          />
          <UserButton />
        </Show>
      </div>
    </header>
  );
}
