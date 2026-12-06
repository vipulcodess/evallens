"use client";

import { useEffect, useState } from "react";
import { fetchBackendHealth, type HealthPayload } from "@/lib/api";

type HealthState =
  | { kind: "loading" }
  | { kind: "ready"; payload: HealthPayload }
  | { kind: "offline"; message: string };

export function StatusBanner() {
  const [state, setState] = useState<HealthState>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    fetchBackendHealth()
      .then((payload) => {
        if (active) {
          setState({ kind: "ready", payload });
        }
      })
      .catch((error: unknown) => {
        if (active) {
          const message = error instanceof Error ? error.message : "Backend unreachable";
          setState({ kind: "offline", message });
        }
      });

    return () => {
      active = false;
    };
  }, []);

  if (state.kind === "loading") {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900/80 px-3 py-1 text-xs text-zinc-400">
        <span className="h-2 w-2 rounded-full bg-zinc-500" />
        <span>Checking API status…</span>
      </div>
    );
  }

  if (state.kind === "offline") {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs text-amber-300">
        <span className="h-2 w-2 rounded-full bg-amber-400" />
        <span>API offline ({state.message})</span>
      </div>
    );
  }

  return (
    <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-300">
      <span className="h-2 w-2 rounded-full bg-emerald-400" />
      <span>
        {state.payload.service} v{state.payload.version} ({state.payload.status})
      </span>
    </div>
  );
}
