"use client";

import { useEffect, useRef, useState } from "react";
import type {
  CitationSource,
  DocumentDetailResponse,
  DocumentSummary,
} from "@/lib/api";
import { splitHighlightedText } from "@/lib/citations";

export type DocumentViewMode = "chunks" | "full";

interface DocumentViewerPaneProps {
  documents: readonly DocumentSummary[];
  selectedDocumentId: string | null;
  activeDocument: DocumentDetailResponse | null;
  isLoadingDocument: boolean;
  isUploading: boolean;
  uploadError: string | null;
  activeSource: CitationSource | null;
  onSelectDocument: (documentId: string) => void;
  onUploadFile: (file: File) => void;
  onDeleteDocument: (documentId: string) => void;
  onClearHighlight: () => void;
}

export function DocumentViewerPane({
  documents,
  selectedDocumentId,
  activeDocument,
  isLoadingDocument,
  isUploading,
  uploadError,
  activeSource,
  onSelectDocument,
  onUploadFile,
  onDeleteDocument,
  onClearHighlight,
}: DocumentViewerPaneProps) {
  const [viewMode, setViewMode] = useState<DocumentViewMode>("chunks");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const highlightedChunkRef = useRef<HTMLDivElement | null>(null);
  const highlightedMarkRef = useRef<HTMLElement | null>(null);

  const activeChunkId = activeSource?.chunk_id ?? null;

  useEffect(() => {
    if (!activeChunkId) {
      return;
    }
    const target =
      viewMode === "chunks" ? highlightedChunkRef.current : highlightedMarkRef.current;
    if (target && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [activeChunkId, activeDocument?.id, viewMode]);

  const highlightForCurrentDoc =
    activeSource && activeDocument && activeSource.document_id === activeDocument.id
      ? splitHighlightedText(
          activeDocument.raw_text,
          activeSource.char_start,
          activeSource.char_end,
          activeSource.content
        )
      : null;

  return (
    <section
      aria-label="Document Viewer Pane"
      data-testid="document-viewer-pane"
      className="flex min-h-[540px] flex-col rounded-xl border border-zinc-800 bg-zinc-900/60"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">Document Viewer</h2>
          <p className="text-xs text-zinc-400">
            Inspect ingested source chunks and exact citation spans.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Document view mode"
            className="inline-flex rounded-lg border border-zinc-800 bg-zinc-950 p-0.5"
          >
            <button
              type="button"
              aria-pressed={viewMode === "chunks"}
              onClick={() => setViewMode("chunks")}
              className={
                viewMode === "chunks"
                  ? "rounded-md bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-100"
                  : "rounded-md px-2.5 py-1 text-xs text-zinc-400 hover:text-zinc-200"
              }
            >
              Chunks
            </button>
            <button
              type="button"
              aria-pressed={viewMode === "full"}
              onClick={() => setViewMode("full")}
              className={
                viewMode === "full"
                  ? "rounded-md bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-100"
                  : "rounded-md px-2.5 py-1 text-xs text-zinc-400 hover:text-zinc-200"
              }
            >
              Full Text
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.md,.markdown,.txt"
            aria-label="Upload document file"
            data-testid="document-upload-input"
            className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) {
                onUploadFile(file);
              }
              event.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
            className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800 disabled:opacity-50"
          >
            {isUploading ? "Ingesting…" : "Upload Document"}
          </button>
        </div>
      </div>

      {uploadError ? (
        <div
          role="alert"
          className="mx-4 mt-3 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
        >
          {uploadError}
        </div>
      ) : null}

      {documents.length > 0 ? (
        <div className="flex items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-950/40 px-4 py-2">
          <div className="flex flex-1 items-center gap-1.5 overflow-x-auto py-0.5">
            {documents.map((doc) => {
              const isSelected = doc.id === selectedDocumentId;
              return (
                <button
                  key={doc.id}
                  type="button"
                  data-testid={`doc-tab-${doc.id}`}
                  aria-pressed={isSelected}
                  onClick={() => onSelectDocument(doc.id)}
                  className={
                    isSelected
                      ? "inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-md border border-indigo-400/50 bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-200"
                      : "inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-200"
                  }
                >
                  <span className="max-w-[160px] truncate">{doc.metadata.filename}</span>
                  <span className="rounded bg-zinc-800/90 px-1 py-0.2 font-mono text-[10px] uppercase text-zinc-400">
                    {doc.metadata.format}
                  </span>
                  <span className="text-[10px] text-zinc-500">{doc.chunk_count}ch</span>
                </button>
              );
            })}
          </div>

          {selectedDocumentId ? (
            <button
              type="button"
              onClick={() => onDeleteDocument(selectedDocumentId)}
              aria-label="Delete selected document"
              className="shrink-0 rounded border border-zinc-800 px-2 py-1 text-[11px] text-zinc-400 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-200"
            >
              Delete
            </button>
          ) : null}
        </div>
      ) : null}

      {activeSource ? (
        <div
          data-testid="active-citation-banner"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-400/20 bg-amber-400/10 px-4 py-2 text-xs text-amber-200"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded border border-amber-400/50 bg-amber-400/20 px-1.5 py-0.5 font-mono font-semibold">
              [{activeSource.citation_index}]
            </span>
            <span className="font-medium">{activeSource.filename}</span>
            {activeSource.section_heading ? (
              <span className="text-amber-300/80">· {activeSource.section_heading}</span>
            ) : null}
            {activeSource.page_number !== null ? (
              <span className="text-amber-300/80">· p.{activeSource.page_number}</span>
            ) : null}
            <span className="font-mono text-[11px] text-amber-300/80">
              · RRF {activeSource.rrf_score.toFixed(4)}
              {activeSource.rerank_score !== null
                ? ` · Rerank ${activeSource.rerank_score.toFixed(3)}`
                : ""}
            </span>
          </div>
          <button
            type="button"
            onClick={onClearHighlight}
            className="rounded px-1.5 py-0.5 text-[11px] text-amber-200/80 underline-offset-2 hover:text-amber-100 hover:underline"
          >
            Clear
          </button>
        </div>
      ) : null}

      <div className="flex-1 overflow-y-auto p-4">
        {isLoadingDocument ? (
          <div className="flex h-full min-h-[240px] items-center justify-center text-xs text-zinc-400">
            Loading document chunks…
          </div>
        ) : activeDocument ? (
          viewMode === "chunks" ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
                <span>
                  {activeDocument.metadata.title || activeDocument.metadata.filename} ·{" "}
                  {activeDocument.chunk_count} chunks · {activeDocument.metadata.word_count} words
                </span>
                <span className="font-mono text-[11px] text-zinc-500">
                  corpus: {activeDocument.corpus_id}
                </span>
              </div>

              {activeDocument.chunks.map((chunk) => {
                const isHighlighted = activeChunkId === chunk.id;
                return (
                  <div
                    key={chunk.id}
                    ref={isHighlighted ? highlightedChunkRef : null}
                    data-testid={`chunk-card-${chunk.id}`}
                    data-highlighted={isHighlighted ? "true" : "false"}
                    className={
                      isHighlighted
                        ? "rounded-lg border border-amber-400 bg-amber-400/10 p-3.5 ring-2 ring-amber-400/30 transition"
                        : "rounded-lg border border-zinc-800 bg-zinc-950/60 p-3.5 transition"
                    }
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono font-semibold text-zinc-300">
                          Chunk #{chunk.metadata.chunk_index + 1}
                        </span>
                        {isHighlighted && activeSource ? (
                          <span className="rounded border border-amber-400/60 bg-amber-400/20 px-1.5 py-0.5 font-mono font-semibold text-amber-200">
                            Cited [{activeSource.citation_index}]
                          </span>
                        ) : null}
                        {chunk.metadata.section_heading ? (
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-300">
                            {chunk.metadata.section_heading}
                          </span>
                        ) : null}
                        {chunk.metadata.page_number !== null ? (
                          <span className="text-zinc-400">Page {chunk.metadata.page_number}</span>
                        ) : null}
                      </div>

                      <span className="font-mono text-zinc-500">
                        {chunk.metadata.char_start}–{chunk.metadata.char_end} ·{" "}
                        {chunk.metadata.token_count} tok
                      </span>
                    </div>

                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-200">
                      {chunk.content}
                    </p>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs text-zinc-400">
                <span>
                  {activeDocument.metadata.filename} ({activeDocument.metadata.char_count} chars)
                </span>
                {highlightForCurrentDoc ? (
                  <span className="text-amber-300">
                    Highlighted chars {activeSource?.char_start}–{activeSource?.char_end}
                  </span>
                ) : null}
              </div>

              <div
                data-testid="full-document-text"
                className="whitespace-pre-wrap rounded-lg border border-zinc-800 bg-zinc-950/80 p-4 font-mono text-xs leading-relaxed text-zinc-200"
              >
                {highlightForCurrentDoc ? (
                  <>
                    <span>{highlightForCurrentDoc.before}</span>
                    <mark
                      ref={highlightedMarkRef}
                      data-testid="highlighted-source-span"
                      className="rounded bg-amber-400/30 px-0.5 text-amber-100 ring-1 ring-amber-400/60"
                    >
                      {highlightForCurrentDoc.match}
                    </mark>
                    <span>{highlightForCurrentDoc.after}</span>
                  </>
                ) : (
                  activeDocument.raw_text
                )}
              </div>
            </div>
          )
        ) : activeSource ? (
          <div
            data-testid="fallback-source-preview"
            className="rounded-lg border border-amber-400 bg-amber-400/10 p-4"
          >
            <div className="mb-2 flex items-center justify-between text-xs text-amber-200">
              <span className="font-semibold">
                [{activeSource.citation_index}] {activeSource.filename}
              </span>
              <span className="font-mono text-[11px]">
                {activeSource.char_start}–{activeSource.char_end}
              </span>
            </div>
            <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-200">
              {activeSource.content}
            </p>
          </div>
        ) : (
          <div className="flex h-full min-h-[260px] flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-950/40 p-6 text-center">
            <p className="text-sm font-medium text-zinc-200">No documents indexed yet</p>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-400">
              Upload a PDF, Markdown, or TXT file to inspect semantic chunks and verify citation
              provenance.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
