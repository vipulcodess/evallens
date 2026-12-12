"use client";

import type { FormEvent } from "react";
import type {
  CitationsEvent,
  CitationSource,
  CorpusSummary,
  DoneEvent,
} from "@/lib/api";
import { CitationText } from "@/components/CitationText";

export interface QATurn {
  id: string;
  question: string;
  answer: string;
  sources: CitationSource[];
  citations: CitationsEvent | null;
  done: DoneEvent | null;
  reranked: boolean;
  error: string | null;
  isStreaming: boolean;
}

interface QueryPaneProps {
  corpora: readonly CorpusSummary[];
  selectedCorpusId: string;
  onSelectCorpus: (corpusId: string) => void;
  question: string;
  onQuestionChange: (value: string) => void;
  topK: number;
  onTopKChange: (topK: number) => void;
  rerank: boolean;
  onRerankChange: (rerank: boolean) => void;
  turns: readonly QATurn[];
  isStreaming: boolean;
  activeTurnId: string | null;
  activeCitationIndex: number | null;
  hasDocuments: boolean;
  onSubmitQuery: () => void;
  onCancelStream: () => void;
  onSelectCitation: (turnId: string, source: CitationSource) => void;
}

export function QueryPane({
  corpora,
  selectedCorpusId,
  onSelectCorpus,
  question,
  onQuestionChange,
  topK,
  onTopKChange,
  rerank,
  onRerankChange,
  turns,
  isStreaming,
  activeTurnId,
  activeCitationIndex,
  hasDocuments,
  onSubmitQuery,
  onCancelStream,
  onSelectCitation,
}: QueryPaneProps) {
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!question.trim() || isStreaming) {
      return;
    }
    onSubmitQuery();
  };

  return (
    <section
      aria-label="Q&A Pane"
      data-testid="qa-pane"
      className="flex min-h-[540px] flex-col rounded-xl border border-zinc-800 bg-zinc-900/60"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">Citation-Grounded Q&amp;A</h2>
          <p className="text-xs text-zinc-400">
            Click any <span className="font-mono text-indigo-300">[1]</span> badge to highlight its
            source chunk.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Corpus</span>
            <select
              aria-label="Filter corpus"
              value={selectedCorpusId}
              onChange={(event) => onSelectCorpus(event.target.value)}
              className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 outline-none focus:border-indigo-400"
            >
              <option value="">All corpora</option>
              {corpora.map((corpus) => (
                <option key={corpus.id} value={corpus.id}>
                  {corpus.name} ({corpus.document_count})
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span>Top K</span>
            <select
              aria-label="Top K chunks"
              value={topK}
              onChange={(event) => onTopKChange(Number(event.target.value))}
              className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 outline-none focus:border-indigo-400"
            >
              <option value={3}>3</option>
              <option value={5}>5</option>
              <option value={8}>8</option>
            </select>
          </label>

          <label className="flex cursor-pointer items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-950/70 px-2 py-1 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={rerank}
              onChange={(event) => onRerankChange(event.target.checked)}
              className="accent-indigo-500"
            />
            <span>Rerank</span>
          </label>
        </div>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {turns.length === 0 ? (
          <div className="flex h-full min-h-[260px] flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-950/40 p-6 text-center">
            <p className="text-sm font-medium text-zinc-200">
              {hasDocuments
                ? "Ask a question over your indexed corpus"
                : "Upload a PDF, Markdown, or TXT file in the Document Viewer to get started"}
            </p>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-400">
              EvalLens retrieves hybrid dense + BM25 chunks, streams a grounded response, and links
              every inline citation directly to its exact source passage.
            </p>
          </div>
        ) : (
          turns.map((turn) => {
            const isActiveTurn = activeTurnId === turn.id;
            return (
              <article
                key={turn.id}
                data-testid={`qa-turn-${turn.id}`}
                className="space-y-3 rounded-lg border border-zinc-800/90 bg-zinc-950/60 p-4"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-sm font-medium text-zinc-100">{turn.question}</p>
                  {turn.isStreaming ? (
                    <span className="shrink-0 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] text-indigo-300">
                      Streaming…
                    </span>
                  ) : null}
                </div>

                {turn.error ? (
                  <div
                    role="alert"
                    className="rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
                  >
                    {turn.error}
                  </div>
                ) : null}

                {turn.answer ? (
                  <CitationText
                    text={turn.answer}
                    sources={turn.sources}
                    activeCitationIndex={isActiveTurn ? activeCitationIndex : null}
                    onSelectCitation={(source) => onSelectCitation(turn.id, source)}
                  />
                ) : turn.isStreaming ? (
                  <p className="text-xs text-zinc-500">Retrieving chunks and generating answer…</p>
                ) : null}

                {turn.citations && turn.citations.invalid_indices.length > 0 ? (
                  <p className="text-xs text-amber-300">
                    Unverified citation indices:{" "}
                    {turn.citations.invalid_indices.map((idx) => `[${idx}]`).join(", ")}
                  </p>
                ) : null}

                {turn.sources.length > 0 ? (
                  <div className="space-y-2 border-t border-zinc-800/80 pt-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                        Retrieved Sources ({turn.sources.length})
                      </span>
                      {turn.done ? (
                        <span className="font-mono text-[11px] text-zinc-500">
                          {turn.done.model} · {turn.done.usage.latency_ms.toFixed(0)} ms ·{" "}
                          {turn.done.usage.total_tokens} tok
                          {turn.reranked ? " · reranked" : ""}
                        </span>
                      ) : null}
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      {turn.sources.map((source) => {
                        const isSelected =
                          isActiveTurn && activeCitationIndex === source.citation_index;
                        return (
                          <button
                            key={`${turn.id}-${source.chunk_id}`}
                            type="button"
                            data-testid={`source-chip-${source.citation_index}`}
                            onClick={() => onSelectCitation(turn.id, source)}
                            className={
                              isSelected
                                ? "inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-amber-400 bg-amber-400/15 px-2 py-1 text-xs text-amber-200 transition"
                                : "inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-300 transition hover:border-zinc-600 hover:bg-zinc-800"
                            }
                          >
                            <span className="font-mono font-semibold text-indigo-300">
                              [{source.citation_index}]
                            </span>
                            <span className="max-w-[160px] truncate">{source.filename}</span>
                            {source.page_number !== null ? (
                              <span className="text-[11px] text-zinc-500">
                                p.{source.page_number}
                              </span>
                            ) : null}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : null}
              </article>
            );
          })
        )}
      </div>

      <form onSubmit={handleSubmit} className="border-t border-zinc-800 p-3">
        <div className="flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(event) => onQuestionChange(event.target.value)}
            placeholder="Ask a question about your indexed documents…"
            aria-label="Ask a question"
            className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-indigo-400"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={onCancelStream}
              className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-medium text-rose-200 transition hover:bg-rose-500/25"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!question.trim()}
              className="rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Ask
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
