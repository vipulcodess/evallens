"use client";

import { useAuth } from "@clerk/nextjs";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type CorpusSummary,
  type DocumentChunk,
  type EvalDatasetRecord,
  type EvalDatasetSummary,
  type GoldenEvalCaseInput,
  createEvalDataset,
  deleteEvalDataset,
  getDocument,
  getEvalDataset,
  importEvalDataset,
  listCorpora,
  listDocuments,
  listEvalDatasets,
  updateEvalDataset,
} from "@/lib/api";

interface EditableCase extends GoldenEvalCaseInput {
  localKey: string;
}

interface CorpusChunkOption {
  chunk: DocumentChunk;
  filename: string;
}

function makeEmptyCase(counter: number): EditableCase {
  return {
    localKey: `draft-case-${counter}`,
    id: null,
    question: "",
    expected_answer: "",
    expected_source_chunk_ids: [],
    tags: [],
    notes: "",
  };
}

function toEditableCases(record: EvalDatasetRecord): EditableCase[] {
  return record.cases.map((item, idx) => ({
    localKey: `${record.id}-${item.id}-${idx}`,
    id: item.id,
    question: item.question,
    expected_answer: item.expected_answer,
    expected_source_chunk_ids: [...item.expected_source_chunk_ids],
    tags: [...item.tags],
    notes: item.notes,
  }));
}

export function EvalDatasetEditor() {
  const { isLoaded, isSignedIn, userId, orgId, getToken } = useAuth();
  const getTokenRef = useRef(getToken);
  const caseCounterRef = useRef<number>(1);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [corpora, setCorpora] = useState<CorpusSummary[]>([]);
  const [datasets, setDatasets] = useState<EvalDatasetSummary[]>([]);
  const [corpusFilter, setCorpusFilter] = useState<string>("");
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);

  const [draftName, setDraftName] = useState<string>("");
  const [draftDescription, setDraftDescription] = useState<string>("");
  const [draftCorpusId, setDraftCorpusId] = useState<string>("default");
  const [draftCases, setDraftCases] = useState<EditableCase[]>(() => [makeEmptyCase(1)]);
  const [isDirty, setIsDirty] = useState<boolean>(false);

  const [chunkInputByKey, setChunkInputByKey] = useState<Record<string, string>>({});
  const [openPickerKey, setOpenPickerKey] = useState<string | null>(null);
  const [corpusChunks, setCorpusChunks] = useState<CorpusChunkOption[]>([]);
  const [isLoadingChunks, setIsLoadingChunks] = useState<boolean>(false);

  const [isLoadingList, setIsLoadingList] = useState<boolean>(false);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [isImporting, setIsImporting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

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

  const applyRecordToDraft = useCallback((record: EvalDatasetRecord) => {
    setSelectedDatasetId(record.id);
    setDraftName(record.name);
    setDraftDescription(record.description);
    setDraftCorpusId(record.corpus_id || "default");
    const editable = toEditableCases(record);
    if (editable.length > 0) {
      setDraftCases(editable);
    } else {
      caseCounterRef.current += 1;
      setDraftCases([makeEmptyCase(caseCounterRef.current)]);
    }
    setIsDirty(false);
    setOpenPickerKey(null);
  }, []);

  const startNewDraft = useCallback(() => {
    caseCounterRef.current += 1;
    setSelectedDatasetId(null);
    setDraftName("");
    setDraftDescription("");
    setDraftCorpusId(corpusFilter || "default");
    setDraftCases([makeEmptyCase(caseCounterRef.current)]);
    setIsDirty(false);
    setErrorMessage(null);
    setStatusMessage(null);
    setOpenPickerKey(null);
  }, [corpusFilter]);

  useEffect(() => {
    if (!isLoaded) {
      return;
    }

    let active = true;

    const loadInitial = async () => {
      setIsLoadingList(true);
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const [corporaResult, datasetsResult] = await Promise.all([
          listCorpora(token).catch(() => null),
          listEvalDatasets(token, corpusFilter || undefined).catch(() => null),
        ]);
        if (!active) {
          return;
        }
        setCorpora(Array.isArray(corporaResult) ? corporaResult : []);
        const nextDatasets = Array.isArray(datasetsResult) ? datasetsResult : [];
        setDatasets(nextDatasets);

        if (nextDatasets.length > 0) {
          const firstId = nextDatasets[0]?.id;
          if (firstId) {
            const detail = await getEvalDataset(firstId, token).catch(() => null);
            if (active && detail) {
              applyRecordToDraft(detail);
            }
          }
        } else {
          setSelectedDatasetId(null);
        }
      } finally {
        if (active) {
          setIsLoadingList(false);
        }
      }
    };

    void loadInitial();

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, userId, orgId, corpusFilter, applyRecordToDraft]);

  useEffect(() => {
    if (!isLoaded) {
      return;
    }

    let active = true;

    const loadChunksForCorpus = async () => {
      setIsLoadingChunks(true);
      try {
        const token = isSignedIn ? ((await getTokenRef.current()) ?? null) : null;
        const docs = await listDocuments(token, draftCorpusId || undefined).catch(() => []);
        if (!active || !Array.isArray(docs) || docs.length === 0) {
          if (active) {
            setCorpusChunks([]);
          }
          return;
        }

        const details = await Promise.all(
          docs.slice(0, 10).map((doc) => getDocument(doc.id, token).catch(() => null))
        );
        if (!active) {
          return;
        }
        const options: CorpusChunkOption[] = [];
        for (const detail of details) {
          if (!detail || !Array.isArray(detail.chunks)) {
            continue;
          }
          for (const chunk of detail.chunks) {
            options.push({
              chunk,
              filename: detail.metadata?.filename || chunk.metadata?.filename || detail.id,
            });
          }
        }
        setCorpusChunks(options);
      } finally {
        if (active) {
          setIsLoadingChunks(false);
        }
      }
    };

    void loadChunksForCorpus();

    return () => {
      active = false;
    };
  }, [isLoaded, isSignedIn, userId, orgId, draftCorpusId]);

  const corpusOptions = useMemo(() => {
    const ids = new Set<string>(["default"]);
    for (const c of corpora) {
      ids.add(c.id);
    }
    if (draftCorpusId.trim()) {
      ids.add(draftCorpusId.trim());
    }
    return Array.from(ids);
  }, [corpora, draftCorpusId]);

  const handleSelectDataset = useCallback(
    async (datasetId: string) => {
      setErrorMessage(null);
      setStatusMessage(null);
      try {
        const token = await resolveToken();
        const detail = await getEvalDataset(datasetId, token);
        applyRecordToDraft(detail);
      } catch (error: unknown) {
        setErrorMessage(error instanceof Error ? error.message : "Failed to load eval dataset");
      }
    },
    [applyRecordToDraft, resolveToken]
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setIsImporting(true);
      setErrorMessage(null);
      setStatusMessage(null);
      try {
        const token = await resolveToken();
        const imported = await importEvalDataset(
          file,
          { corpusId: draftCorpusId || "default" },
          token
        );
        const refreshed = await listEvalDatasets(token, corpusFilter || undefined).catch(() => null);
        if (Array.isArray(refreshed)) {
          setDatasets(refreshed);
        } else {
          setDatasets((prev) => [imported, ...prev.filter((d) => d.id !== imported.id)]);
        }
        applyRecordToDraft(imported);
        setStatusMessage(
          `Imported "${imported.name}" (${imported.case_count} ${
            imported.case_count === 1 ? "case" : "cases"
          }).`
        );
      } catch (error: unknown) {
        setErrorMessage(error instanceof Error ? error.message : "Failed to import dataset file");
      } finally {
        setIsImporting(false);
      }
    },
    [applyRecordToDraft, corpusFilter, draftCorpusId, resolveToken]
  );

  const handleSaveDataset = useCallback(async () => {
    const trimmedName = draftName.trim();
    if (!trimmedName) {
      setErrorMessage("Dataset name is required.");
      return;
    }

    for (let i = 0; i < draftCases.length; i += 1) {
      const item = draftCases[i];
      if (!item || !item.question.trim() || !item.expected_answer.trim()) {
        setErrorMessage(`Case ${i + 1} requires both a question and an expected answer.`);
        return;
      }
    }

    setIsSaving(true);
    setErrorMessage(null);
    setStatusMessage(null);

    const payloadCases: GoldenEvalCaseInput[] = draftCases.map((item) => ({
      id: item.id ?? undefined,
      question: item.question.trim(),
      expected_answer: item.expected_answer.trim(),
      expected_source_chunk_ids: item.expected_source_chunk_ids,
      tags: item.tags ?? [],
      notes: item.notes ?? "",
    }));

    try {
      const token = await resolveToken();
      const saved = selectedDatasetId
        ? await updateEvalDataset(
            selectedDatasetId,
            {
              name: trimmedName,
              description: draftDescription.trim(),
              corpus_id: draftCorpusId.trim() || "default",
              cases: payloadCases,
            },
            token
          )
        : await createEvalDataset(
            {
              name: trimmedName,
              description: draftDescription.trim(),
              corpus_id: draftCorpusId.trim() || "default",
              cases: payloadCases,
            },
            token
          );

      const refreshed = await listEvalDatasets(token, corpusFilter || undefined).catch(() => null);
      if (Array.isArray(refreshed)) {
        setDatasets(refreshed);
      } else {
        setDatasets((prev) => [saved, ...prev.filter((d) => d.id !== saved.id)]);
      }
      applyRecordToDraft(saved);
      setStatusMessage(
        `Saved "${saved.name}" with ${saved.case_count} ${
          saved.case_count === 1 ? "case" : "cases"
        }.`
      );
    } catch (error: unknown) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to save eval dataset");
    } finally {
      setIsSaving(false);
    }
  }, [
    applyRecordToDraft,
    corpusFilter,
    draftCases,
    draftCorpusId,
    draftDescription,
    draftName,
    resolveToken,
    selectedDatasetId,
  ]);

  const handleDeleteDataset = useCallback(async () => {
    if (!selectedDatasetId) {
      return;
    }
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const token = await resolveToken();
      await deleteEvalDataset(selectedDatasetId, token);
      const remaining = datasets.filter((d) => d.id !== selectedDatasetId);
      setDatasets(remaining);
      if (remaining[0]) {
        const detail = await getEvalDataset(remaining[0].id, token).catch(() => null);
        if (detail) {
          applyRecordToDraft(detail);
        } else {
          startNewDraft();
        }
      } else {
        startNewDraft();
      }
      setStatusMessage("Deleted golden eval dataset.");
    } catch (error: unknown) {
      setErrorMessage(error instanceof Error ? error.message : "Failed to delete dataset");
    }
  }, [applyRecordToDraft, datasets, resolveToken, selectedDatasetId, startNewDraft]);

  const handleExportJson = useCallback(() => {
    const exportPayload = {
      name: draftName.trim() || "golden-eval-dataset",
      description: draftDescription.trim(),
      corpus_id: draftCorpusId.trim() || "default",
      cases: draftCases.map((item) => ({
        ...(item.id ? { id: item.id } : {}),
        question: item.question.trim(),
        expected_answer: item.expected_answer.trim(),
        expected_source_chunk_ids: item.expected_source_chunk_ids,
        tags: item.tags ?? [],
        notes: item.notes ?? "",
      })),
    };
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    const slug = (draftName.trim() || "golden-eval-dataset")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    anchor.download = `${slug || "golden-eval-dataset"}.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  }, [draftCases, draftCorpusId, draftDescription, draftName]);

  const updateCaseField = useCallback(
    (localKey: string, updater: (prev: EditableCase) => EditableCase) => {
      setDraftCases((prev) => prev.map((item) => (item.localKey === localKey ? updater(item) : item)));
      setIsDirty(true);
    },
    []
  );

  const handleAddCase = useCallback(() => {
    caseCounterRef.current += 1;
    setDraftCases((prev) => [...prev, makeEmptyCase(caseCounterRef.current)]);
    setIsDirty(true);
  }, []);

  const handleRemoveCase = useCallback((localKey: string) => {
    setDraftCases((prev) => {
      if (prev.length <= 1) {
        caseCounterRef.current += 1;
        return [makeEmptyCase(caseCounterRef.current)];
      }
      return prev.filter((item) => item.localKey !== localKey);
    });
    setIsDirty(true);
  }, []);

  const handleAddChunkId = useCallback(
    (localKey: string, chunkId: string) => {
      const cleaned = chunkId.trim();
      if (!cleaned) {
        return;
      }
      updateCaseField(localKey, (item) => {
        if (item.expected_source_chunk_ids.includes(cleaned)) {
          return item;
        }
        return {
          ...item,
          expected_source_chunk_ids: [...item.expected_source_chunk_ids, cleaned],
        };
      });
      setChunkInputByKey((prev) => ({ ...prev, [localKey]: "" }));
    },
    [updateCaseField]
  );

  const handleToggleChunkId = useCallback(
    (localKey: string, chunkId: string) => {
      updateCaseField(localKey, (item) => {
        const exists = item.expected_source_chunk_ids.includes(chunkId);
        return {
          ...item,
          expected_source_chunk_ids: exists
            ? item.expected_source_chunk_ids.filter((id) => id !== chunkId)
            : [...item.expected_source_chunk_ids, chunkId],
        };
      });
    },
    [updateCaseField]
  );

  return (
    <section
      aria-label="Golden Eval Dataset Editor"
      data-testid="eval-dataset-editor"
      className="grid gap-5 lg:grid-cols-[290px_1fr]"
    >
      <aside className="flex flex-col rounded-xl border border-zinc-800 bg-zinc-900/60">
        <div className="space-y-3 border-b border-zinc-800 p-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-zinc-100">Golden Datasets</h2>
              <p className="text-xs text-zinc-400">Upload or author benchmark suites.</p>
            </div>
            <button
              type="button"
              onClick={startNewDraft}
              className="rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/25"
            >
              + New
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".json,.jsonl,.csv"
            aria-label="Upload golden dataset file"
            data-testid="dataset-upload-input"
            className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) {
                void handleUploadFile(file);
              }
              event.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={isImporting}
            onClick={() => fileInputRef.current?.click()}
            className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800 disabled:opacity-50"
          >
            {isImporting ? "Importing…" : "Upload JSON / JSONL / CSV"}
          </button>

          <div>
            <label htmlFor="dataset-corpus-filter" className="sr-only">
              Filter datasets by corpus
            </label>
            <select
              id="dataset-corpus-filter"
              value={corpusFilter}
              onChange={(event) => setCorpusFilter(event.target.value)}
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">All corpora</option>
              {corpusOptions.map((cid) => (
                <option key={cid} value={cid}>
                  Corpus: {cid}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto p-3">
          {isLoadingList ? (
            <p className="px-2 py-4 text-xs text-zinc-400">Loading datasets…</p>
          ) : datasets.length === 0 ? (
            <div className="rounded-lg border border-dashed border-zinc-800 bg-zinc-950/40 p-3 text-xs text-zinc-400">
              No saved golden datasets yet. Create one on the right or import a `.json`, `.jsonl`,
              or `.csv` file.
            </div>
          ) : (
            datasets.map((dataset) => {
              const isSelected = dataset.id === selectedDatasetId;
              return (
                <button
                  key={dataset.id}
                  type="button"
                  data-testid={`dataset-item-${dataset.id}`}
                  aria-pressed={isSelected}
                  onClick={() => {
                    void handleSelectDataset(dataset.id);
                  }}
                  className={
                    isSelected
                      ? "w-full rounded-lg border border-indigo-500/40 bg-indigo-500/10 p-2.5 text-left"
                      : "w-full rounded-lg border border-zinc-800 bg-zinc-950/50 p-2.5 text-left transition hover:border-zinc-700"
                  }
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-medium text-zinc-100">
                      {dataset.name}
                    </span>
                    <span className="shrink-0 rounded-full bg-zinc-800 px-2 py-0.5 text-[10px] text-zinc-300">
                      {dataset.case_count} {dataset.case_count === 1 ? "case" : "cases"}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-[11px] text-zinc-400">
                    <span className="font-mono">{dataset.corpus_id}</span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </aside>

      <div className="flex flex-col rounded-xl border border-zinc-800 bg-zinc-900/60">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-zinc-100">
                {selectedDatasetId ? "Edit Golden Dataset" : "New Golden Dataset"}
              </h2>
              {selectedDatasetId ? (
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                  {selectedDatasetId}
                </span>
              ) : null}
              {isDirty ? (
                <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                  Unsaved changes
                </span>
              ) : null}
            </div>
            <p className="text-xs text-zinc-400">
              Define golden questions, reference answers, and expected source chunk IDs.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleExportJson}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800"
            >
              Export JSON
            </button>
            {selectedDatasetId ? (
              <button
                type="button"
                onClick={() => {
                  void handleDeleteDataset();
                }}
                className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20"
              >
                Delete
              </button>
            ) : null}
            <button
              type="button"
              disabled={isSaving}
              onClick={() => {
                void handleSaveDataset();
              }}
              className="rounded-lg bg-indigo-500 px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-indigo-400 disabled:opacity-50"
            >
              {isSaving ? "Saving…" : selectedDatasetId ? "Save Changes" : "Save Dataset"}
            </button>
          </div>
        </div>

        <div className="space-y-4 p-4">
          {errorMessage ? (
            <div
              role="alert"
              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
            >
              {errorMessage}
            </div>
          ) : null}

          {statusMessage ? (
            <div
              role="status"
              className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200"
            >
              {statusMessage}
            </div>
          ) : null}

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="dataset-name-input"
                className="mb-1 block text-xs font-medium text-zinc-300"
              >
                Dataset Name
              </label>
              <input
                id="dataset-name-input"
                type="text"
                value={draftName}
                onChange={(event) => {
                  setDraftName(event.target.value);
                  setIsDirty(true);
                }}
                placeholder="e.g., Hybrid Retrieval Golden Set v1"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="dataset-corpus-input"
                className="mb-1 block text-xs font-medium text-zinc-300"
              >
                Target Corpus
              </label>
              <select
                id="dataset-corpus-input"
                value={draftCorpusId}
                onChange={(event) => {
                  setDraftCorpusId(event.target.value);
                  setIsDirty(true);
                }}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                {corpusOptions.map((cid) => (
                  <option key={cid} value={cid}>
                    {cid}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label
              htmlFor="dataset-description-input"
              className="mb-1 block text-xs font-medium text-zinc-300"
            >
              Description
            </label>
            <input
              id="dataset-description-input"
              type="text"
              value={draftDescription}
              onChange={(event) => {
                setDraftDescription(event.target.value);
                setIsDirty(true);
              }}
              placeholder="Optional scope or evaluation notes"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-between pt-2">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-300">
              Test Cases ({draftCases.length})
            </h3>
            <button
              type="button"
              onClick={handleAddCase}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-800"
            >
              + Add Test Case
            </button>
          </div>

          <div className="space-y-4">
            {draftCases.map((item, idx) => {
              const pickerOpen = openPickerKey === item.localKey;
              const pendingChunkInput = chunkInputByKey[item.localKey] ?? "";

              return (
                <div
                  key={item.localKey}
                  data-testid={`eval-case-card-${idx}`}
                  className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-zinc-200">Case {idx + 1}</span>
                      {item.id ? (
                        <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                          {item.id}
                        </span>
                      ) : null}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleRemoveCase(item.localKey)}
                      aria-label={`Remove case ${idx + 1}`}
                      className="text-xs text-zinc-400 transition hover:text-rose-300"
                    >
                      Remove
                    </button>
                  </div>

                  <div className="grid gap-3 md:grid-cols-2">
                    <div>
                      <label
                        htmlFor={`case-question-${item.localKey}`}
                        className="mb-1 block text-xs font-medium text-zinc-300"
                      >
                        Question
                      </label>
                      <textarea
                        id={`case-question-${item.localKey}`}
                        rows={3}
                        value={item.question}
                        onChange={(event) =>
                          updateCaseField(item.localKey, (prev) => ({
                            ...prev,
                            question: event.target.value,
                          }))
                        }
                        placeholder="Ask a question grounded in the target corpus…"
                        className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor={`case-expected-answer-${item.localKey}`}
                        className="mb-1 block text-xs font-medium text-zinc-300"
                      >
                        Expected Answer
                      </label>
                      <textarea
                        id={`case-expected-answer-${item.localKey}`}
                        rows={3}
                        value={item.expected_answer}
                        onChange={(event) =>
                          updateCaseField(item.localKey, (prev) => ({
                            ...prev,
                            expected_answer: event.target.value,
                          }))
                        }
                        placeholder="Authoritative golden reference answer…"
                        className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-medium text-zinc-300">
                        Expected Source Chunk IDs ({item.expected_source_chunk_ids.length})
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setOpenPickerKey((prev) =>
                            prev === item.localKey ? null : item.localKey
                          )
                        }
                        className="rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 transition hover:border-indigo-400 hover:text-indigo-200"
                      >
                        {pickerOpen ? "Hide Corpus Chunks" : "Pick from Corpus Chunks"}
                      </button>
                    </div>

                    {item.expected_source_chunk_ids.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {item.expected_source_chunk_ids.map((chunkId) => (
                          <span
                            key={chunkId}
                            className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 font-mono text-[11px] text-indigo-200"
                          >
                            {chunkId}
                            <button
                              type="button"
                              aria-label={`Remove chunk ${chunkId} from case ${idx + 1}`}
                              onClick={() => handleToggleChunkId(item.localKey, chunkId)}
                              className="text-indigo-300 hover:text-white"
                            >
                              ×
                            </button>
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[11px] text-zinc-500">
                        No expected source chunks attached yet.
                      </p>
                    )}

                    <div className="flex gap-2">
                      <label htmlFor={`case-chunk-input-${item.localKey}`} className="sr-only">
                        Add chunk ID for case {idx + 1}
                      </label>
                      <input
                        id={`case-chunk-input-${item.localKey}`}
                        type="text"
                        value={pendingChunkInput}
                        onChange={(event) =>
                          setChunkInputByKey((prev) => ({
                            ...prev,
                            [item.localKey]: event.target.value,
                          }))
                        }
                        onKeyDown={(event) => {
                          if (event.key === "Enter") {
                            event.preventDefault();
                            handleAddChunkId(item.localKey, pendingChunkInput);
                          }
                        }}
                        placeholder="Enter chunk ID (e.g., doc_1_chunk_0)"
                        className="flex-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs font-mono text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => handleAddChunkId(item.localKey, pendingChunkInput)}
                        className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1 text-xs font-medium text-zinc-200 transition hover:border-zinc-500"
                      >
                        Add Chunk
                      </button>
                    </div>

                    {pickerOpen ? (
                      <div
                        data-testid={`chunk-picker-${idx}`}
                        className="max-h-52 space-y-1.5 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-900 p-2.5"
                      >
                        {isLoadingChunks ? (
                          <p className="text-xs text-zinc-400">Loading corpus chunks…</p>
                        ) : corpusChunks.length === 0 ? (
                          <p className="text-xs text-zinc-400">
                            No chunks found in corpus &ldquo;{draftCorpusId}&rdquo;. Ingest
                            documents first or enter chunk IDs manually.
                          </p>
                        ) : (
                          corpusChunks.map(({ chunk, filename }) => {
                            const checked = item.expected_source_chunk_ids.includes(chunk.id);
                            return (
                              <button
                                key={chunk.id}
                                type="button"
                                onClick={() => handleToggleChunkId(item.localKey, chunk.id)}
                                className={
                                  checked
                                    ? "w-full rounded-md border border-indigo-500/50 bg-indigo-500/15 p-2 text-left"
                                    : "w-full rounded-md border border-zinc-800 bg-zinc-950/60 p-2 text-left transition hover:border-zinc-700"
                                }
                              >
                                <div className="flex items-center justify-between gap-2 text-[11px]">
                                  <span className="font-mono text-indigo-300">{chunk.id}</span>
                                  <span className="text-zinc-400">
                                    {filename} · #{chunk.metadata.chunk_index}
                                  </span>
                                </div>
                                <p className="mt-1 line-clamp-2 text-[11px] text-zinc-300">
                                  {chunk.content}
                                </p>
                              </button>
                            );
                          })
                        )}
                      </div>
                    ) : null}
                  </div>

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor={`case-tags-${item.localKey}`}
                        className="mb-1 block text-[11px] font-medium text-zinc-400"
                      >
                        Tags (comma-separated)
                      </label>
                      <input
                        id={`case-tags-${item.localKey}`}
                        type="text"
                        value={(item.tags ?? []).join(", ")}
                        onChange={(event) => {
                          const parsedTags = event.target.value
                            .split(",")
                            .map((t) => t.trim())
                            .filter(Boolean);
                          updateCaseField(item.localKey, (prev) => ({
                            ...prev,
                            tags: parsedTags,
                          }));
                        }}
                        placeholder="retrieval, citation, regression"
                        className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor={`case-notes-${item.localKey}`}
                        className="mb-1 block text-[11px] font-medium text-zinc-400"
                      >
                        Notes
                      </label>
                      <input
                        id={`case-notes-${item.localKey}`}
                        type="text"
                        value={item.notes ?? ""}
                        onChange={(event) =>
                          updateCaseField(item.localKey, (prev) => ({
                            ...prev,
                            notes: event.target.value,
                          }))
                        }
                        placeholder="Optional evaluator notes"
                        className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
