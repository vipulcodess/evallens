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
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col justify-center px-6 py-12">
      <div className="space-y-8">
        <WorkspaceHeader />

        <div className="space-y-6">
          <StatusBanner />
          <div className="space-y-3">
            <h1 className="text-4xl font-semibold tracking-tight text-zinc-50 sm:text-5xl">
              EvalLens
            </h1>
            <p className="max-w-2xl text-lg text-zinc-400">
              Production RAG &amp; LLM Benchmarking Studio. Upload documents, inspect
              citation-grounded answers, and track model regressions across golden evaluation
              datasets.
            </p>
          </div>

          <section className="grid gap-4 pt-4 sm:grid-cols-3">
            {CAPABILITIES.map((item) => (
              <div
                key={item.title}
                className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5"
              >
                <h2 className="text-sm font-medium text-zinc-100">{item.title}</h2>
                <p className="mt-2 text-sm leading-relaxed text-zinc-400">{item.description}</p>
              </div>
            ))}
          </section>
        </div>
      </div>
    </main>
  );
}
