"use client";

import { useAuth } from "@clerk/nextjs";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  type CitationSource,
  type CorpusSummary,
  type DocumentDetailResponse,
  type DocumentSummary,
  deleteDocument,
  getDocument,
  ingestDocument,
  listCorpora,
  listDocuments,
  streamQuery,
} from "@/lib/api";
import { DocumentViewerPane } from "@/components/DocumentViewerPane";
import { type QATurn, QueryPane } from "@/components/QueryPane";

interface ActiveCitationSelection {
  turnId: string;
  source: CitationSource;
}

export function SplitPaneWorkspace() {
  const { isLoaded, isSignedIn, userId, orgId, getToken } = useAuth();
  const getTokenRef = useRef(getToken);

  const [corpora, setCorpora] = useState<CorpusSummary[]>([]);
  const [selectedCorpusId, setSelectedCorpusId] = useState<string>("");
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null);
  const [documentsById, setDocumentsById] = useState<Record<string, DocumentDetailResponse>>({});
  const [failedDocIds, setFailedDocIds] = useState<Record<string, boolean>>({});
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  const [question, setQuestion] = useState<string>("");
  const [topK, setTopK] = useState<number>(5);
  const [rerank, setRerank] = useState<boolean>(true);
  const [turns, setTurns] = useState<QATurn[]>([]);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [activeSelection, setActiveSelection] = useState<ActiveCitationSelection | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const turnCounterRef = useRef<number>(0);

  useEffect(() => {
    getTokenRef.current = getToken;
  }, [getToken]);

  const resolveToken = useCallback(async (): Promise<string | null> => {
    if (!isSignedIn) {
      return null;
    }
    const token = await getTokenRef.current();
    return token ?? null;
  }, [isSignedIn]);

  useEffect(() => {
    if (!isLoaded) {
      return;
    }

    let active = true;

    const loadWorkspace = async () => {
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const [corporaResult, docsResult] = await Promise.all([
          listCorpora(token).catch(() => null),
          listDocuments(token, selectedCorpusId || undefined).catch(() => null),
        ]);
        if (!active) {
          return;
        }

        const nextCorpora = Array.isArray(corporaResult) ? corporaResult : [];
        const nextDocs = Array.isArray(docsResult) ? docsResult : [];

        setCorpora(nextCorpora);
        setDocuments(nextDocs);
        setWorkspaceError(null);

        if (nextDocs.length > 0) {
          setSelectedDocumentId((prev) => {
            if (prev && nextDocs.some((doc) => doc.id === prev)) {
              return prev;
            }
            return nextDocs[0]?.id ?? null;
          });
        } else {
          setSelectedDocumentId(null);
        }
      } catch {
        if (active) {
          setCorpora([]);
          setDocuments([]);
        }
      }
    };

    void loadWorkspace();

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, userId, orgId, selectedCorpusId]);

  useEffect(() => {
    if (!selectedDocumentId || documentsById[selectedDocumentId] || failedDocIds[selectedDocumentId]) {
      return;
    }

    let active = true;

    const loadDetail = async () => {
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const detail = await getDocument(selectedDocumentId, token);
        if (active && detail && typeof detail.id === "string") {
          setDocumentsById((prev) => ({ ...prev, [detail.id]: detail }));
        }
      } catch (error: unknown) {
        if (active) {
          const message = error instanceof Error ? error.message : "Failed to load document";
          setFailedDocIds((prev) => ({ ...prev, [selectedDocumentId]: true }));
          setWorkspaceError(message);
        }
      }
    };

    void loadDetail();

    return () => {
      active = false;
    };
  }, [selectedDocumentId, documentsById, failedDocIds, isSignedIn]);

  const handleSelectDocument = useCallback((documentId: string) => {
    setSelectedDocumentId(documentId);
    setWorkspaceError(null);
    setFailedDocIds((prev) => {
      if (!prev[documentId]) {
        return prev;
      }
      const next = { ...prev };
      delete next[documentId];
      return next;
    });
  }, []);

  const handleUploadFile = useCallback(
    async (file: File) => {
      setIsUploading(true);
      setUploadError(null);
      setWorkspaceError(null);
      try {
        const token = await resolveToken();
        const targetCorpus = selectedCorpusId || "default";
        const ingested = await ingestDocument(file, { corpusId: targetCorpus }, token);

        let detail: DocumentDetailResponse | null = null;
        try {
          detail = await getDocument(ingested.id, token);
        } catch {
          detail = {
            id: ingested.id,
            corpus_id: ingested.corpus_id,
            scope_key: ingested.scope_key,
            created_by: ingested.created_by,
            org_id: ingested.org_id,
            raw_text: ingested.chunks.map((chunk) => chunk.content).join("\n\n"),
            chunk_count: ingested.chunk_count,
            metadata: ingested.metadata,
            chunks: ingested.chunks,
          };
        }

        setDocumentsById((prev) => ({ ...prev, [detail.id]: detail }));
        setSelectedDocumentId(detail.id);

        const [corporaResult, docsResult] = await Promise.all([
          listCorpora(token).catch(() => null),
          listDocuments(token, selectedCorpusId || undefined).catch(() => null),
        ]);

        if (Array.isArray(corporaResult)) {
          setCorpora(corporaResult);
        }
        if (Array.isArray(docsResult)) {
          setDocuments(docsResult);
        } else {
          setDocuments((prev) => [
            {
              id: ingested.id,
              corpus_id: ingested.corpus_id,
              scope_key: ingested.scope_key,
              created_by: ingested.created_by,
              org_id: ingested.org_id,
              chunk_count: ingested.chunk_count,
              metadata: ingested.metadata,
            },
            ...prev.filter((doc) => doc.id !== ingested.id),
          ]);
        }
      } catch (error: unknown) {
        const message = error instanceof Error ? error.message : "Failed to ingest document";
        setUploadError(message);
      } finally {
        setIsUploading(false);
      }
    },
    [resolveToken, selectedCorpusId]
  );

  const handleDeleteDocument = useCallback(
    async (documentId: string) => {
      setWorkspaceError(null);
      try {
        const token = await resolveToken();
        await deleteDocument(documentId, token);

        setDocuments((prev) => {
          const remaining = prev.filter((doc) => doc.id !== documentId);
          setSelectedDocumentId((current) =>
            current === documentId ? (remaining[0]?.id ?? null) : current
          );
          return remaining;
        });

        setDocumentsById((prev) => {
          const next = { ...prev };
          delete next[documentId];
          return next;
        });

        setActiveSelection((prev) =>
          prev?.source.document_id === documentId ? null : prev
        );
      } catch (error: unknown) {
        const message = error instanceof Error ? error.message : "Failed to delete document";
        setWorkspaceError(message);
      }
    },
    [resolveToken]
  );

  const handleSelectCitation = useCallback((turnId: string, source: CitationSource) => {
    setActiveSelection({ turnId, source });
    setSelectedDocumentId(source.document_id);
    setFailedDocIds((prev) => {
      if (!prev[source.document_id]) {
        return prev;
      }
      const next = { ...prev };
      delete next[source.document_id];
      return next;
    });
  }, []);

  const handleCancelStream = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setTurns((prev) => prev.map((turn) => (turn.isStreaming ? { ...turn, isStreaming: false } : turn)));
  }, []);

  const handleSubmitQuery = useCallback(async () => {
    const trimmed = question.trim();
    if (!trimmed || isStreaming) {
      return;
    }

    const turnId = `turn-${++turnCounterRef.current}`;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setQuestion("");
    setIsStreaming(true);
    setActiveSelection(null);
    setWorkspaceError(null);

    setTurns((prev) => [
      ...prev,
      {
        id: turnId,
        question: trimmed,
        answer: "",
        sources: [],
        citations: null,
        done: null,
        reranked: false,
        error: null,
        isStreaming: true,
      },
    ]);

    try {
      const token = await resolveToken();
      await streamQuery(
        {
          query: trimmed,
          corpus_id: selectedCorpusId || undefined,
          top_k: topK,
          rerank,
        },
        {
          onSources: (sourcesEvent) => {
            setTurns((prev) =>
              prev.map((turn) =>
                turn.id === turnId
                  ? {
                      ...turn,
                      sources: sourcesEvent.sources,
                      reranked: sourcesEvent.reranked,
                    }
                  : turn
              )
            );
          },
          onToken: (tokenEvent) => {
            setTurns((prev) =>
              prev.map((turn) =>
                turn.id === turnId ? { ...turn, answer: turn.answer + tokenEvent.delta } : turn
              )
            );
          },
          onCitations: (citationsEvent) => {
            setTurns((prev) =>
              prev.map((turn) =>
                turn.id === turnId
                  ? { ...turn, answer: citationsEvent.answer, citations: citationsEvent }
                  : turn
              )
            );
          },
          onDone: (doneEvent) => {
            setTurns((prev) =>
              prev.map((turn) =>
                turn.id === turnId ? { ...turn, done: doneEvent, isStreaming: false } : turn
              )
            );
          },
          onError: (errorEvent) => {
            setTurns((prev) =>
              prev.map((turn) =>
                turn.id === turnId
                  ? { ...turn, error: errorEvent.message, isStreaming: false }
                  : turn
              )
            );
          },
        },
        { token, signal: controller.signal }
      );
    } catch (error: unknown) {
      if (controller.signal.aborted) {
        return;
      }
      const message = error instanceof Error ? error.message : "Query failed";
      setTurns((prev) =>
        prev.map((turn) =>
          turn.id === turnId ? { ...turn, error: message, isStreaming: false } : turn
        )
      );
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsStreaming(false);
      setTurns((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, isStreaming: false } : turn))
      );
    }
  }, [isStreaming, question, rerank, resolveToken, selectedCorpusId, topK]);

  const activeDocument = selectedDocumentId ? (documentsById[selectedDocumentId] ?? null) : null;
  const isLoadingDocument = Boolean(
    selectedDocumentId && !activeDocument && !failedDocIds[selectedDocumentId]
  );

  return (
    <div className="space-y-3" data-testid="split-pane-workspace">
      {workspaceError ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
        >
          {workspaceError}
        </div>
      ) : null}

      <div className="grid gap-5 lg:grid-cols-2">
        <QueryPane
          corpora={corpora}
          selectedCorpusId={selectedCorpusId}
          onSelectCorpus={setSelectedCorpusId}
          question={question}
          onQuestionChange={setQuestion}
          topK={topK}
          onTopKChange={setTopK}
          rerank={rerank}
          onRerankChange={setRerank}
          turns={turns}
          isStreaming={isStreaming}
          activeTurnId={activeSelection?.turnId ?? null}
          activeCitationIndex={activeSelection?.source.citation_index ?? null}
          hasDocuments={documents.length > 0}
          onSubmitQuery={() => {
            void handleSubmitQuery();
          }}
          onCancelStream={handleCancelStream}
          onSelectCitation={handleSelectCitation}
        />

        <DocumentViewerPane
          documents={documents}
          selectedDocumentId={selectedDocumentId}
          activeDocument={activeDocument}
          isLoadingDocument={isLoadingDocument}
          isUploading={isUploading}
          uploadError={uploadError}
          activeSource={activeSelection?.source ?? null}
          onSelectDocument={handleSelectDocument}
          onUploadFile={(file) => {
            void handleUploadFile(file);
          }}
          onDeleteDocument={(documentId) => {
            void handleDeleteDocument(documentId);
          }}
          onClearHighlight={() => setActiveSelection(null)}
        />
      </div>
    </div>
  );
}
