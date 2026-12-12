import { SplitPaneWorkspace } from "@/components/SplitPaneWorkspace";
import { StatusBanner } from "@/components/StatusBanner";
import { WorkspaceHeader } from "@/components/WorkspaceHeader";

const CAPABILITIES = [
  {
    title: "Hybrid RAG Pipeline",
    description:
      "Overlapping semantic chunking combined with dense vector + BM25 Reciprocal Rank Fusion and reranking.",
  },
  {
    title: "Inline Citation Provenance",
    description:
      "Streaming SSE responses with clickable [1], [2] badges anchored directly to source document chunks.",
  },
  {
    title: "Automated Eval Engine",
    description:
      "Benchmark OpenRouter models on Faithfulness, Answer Relevance, Context Recall, MRR, and p95 latency.",
  },
] as const;

export default function HomePage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-7xl flex-col px-6 py-8">
      <div className="space-y-6">
        <WorkspaceHeader />

        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-2">
            <StatusBanner />
            <h1 className="text-3xl font-semibold tracking-tight text-zinc-50 sm:text-4xl">
              EvalLens
            </h1>
            <p className="max-w-2xl text-sm text-zinc-400">
              Production RAG &amp; LLM Benchmarking Studio. Upload documents, inspect
              citation-grounded answers, and track model regressions across golden evaluation
              datasets.
            </p>
          </div>
        </div>

        <SplitPaneWorkspace />

        <section className="grid gap-4 pt-2 sm:grid-cols-3">
          {CAPABILITIES.map((item) => (
            <div
              key={item.title}
              className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4"
            >
              <h2 className="text-sm font-medium text-zinc-100">{item.title}</h2>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{item.description}</p>
            </div>
          ))}
        </section>
      </div>
    </main>
  );
}
