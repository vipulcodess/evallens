"use client";

import { useState } from "react";
import { EvalDatasetEditor } from "@/components/EvalDatasetEditor";
import { ModelComparisonMatrix } from "@/components/ModelComparisonMatrix";
import { RunDiffView } from "@/components/RunDiffView";
import { SplitPaneWorkspace } from "@/components/SplitPaneWorkspace";

type StudioTab = "workspace" | "datasets" | "comparison" | "diff";

export function StudioWorkspace() {
  const [activeTab, setActiveTab] = useState<StudioTab>("workspace");

  return (
    <div className="space-y-4">
      <div
        role="tablist"
        aria-label="EvalLens Studio views"
        className="inline-flex rounded-xl border border-zinc-800 bg-zinc-900/80 p-1"
      >
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "workspace"}
          onClick={() => setActiveTab("workspace")}
          className={
            activeTab === "workspace"
              ? "rounded-lg bg-zinc-800 px-3.5 py-1.5 text-xs font-medium text-zinc-50"
              : "rounded-lg px-3.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:text-zinc-200"
          }
        >
          Q&amp;A &amp; Citations
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "datasets"}
          onClick={() => setActiveTab("datasets")}
          className={
            activeTab === "datasets"
              ? "rounded-lg bg-zinc-800 px-3.5 py-1.5 text-xs font-medium text-zinc-50"
              : "rounded-lg px-3.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:text-zinc-200"
          }
        >
          Golden Eval Datasets
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "comparison"}
          onClick={() => setActiveTab("comparison")}
          className={
            activeTab === "comparison"
              ? "rounded-lg bg-zinc-800 px-3.5 py-1.5 text-xs font-medium text-zinc-50"
              : "rounded-lg px-3.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:text-zinc-200"
          }
        >
          Model Comparison
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "diff"}
          onClick={() => setActiveTab("diff")}
          className={
            activeTab === "diff"
              ? "rounded-lg bg-zinc-800 px-3.5 py-1.5 text-xs font-medium text-zinc-50"
              : "rounded-lg px-3.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:text-zinc-200"
          }
        >
          Run Diff
        </button>
      </div>

      {activeTab === "workspace" && <SplitPaneWorkspace />}
      {activeTab === "datasets" && <EvalDatasetEditor />}
      {activeTab === "comparison" && <ModelComparisonMatrix />}
      {activeTab === "diff" && <RunDiffView />}
    </div>
  );
}
