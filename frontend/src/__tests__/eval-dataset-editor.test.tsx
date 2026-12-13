import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvalDatasetEditor } from "@/components/EvalDatasetEditor";

vi.mock("@clerk/nextjs", () => ({
  useAuth: () => ({
    isLoaded: true,
    isSignedIn: true,
    userId: "user_alice",
    orgId: null,
    getToken: vi.fn().mockResolvedValue("tok_test"),
  }),
}));

const SAMPLE_CORPUS = {
  id: "default",
  name: "Default Corpus",
  description: "",
  scope_key: "user:user_alice",
  created_by: "user_alice",
  org_id: null,
  document_count: 1,
  chunk_count: 2,
  created_at: "2026-12-13T00:00:00Z",
};

const SAMPLE_DOC_DETAIL = {
  id: "doc_1",
  corpus_id: "default",
  scope_key: "user:user_alice",
  created_by: "user_alice",
  org_id: null,
  raw_text: "RRF merges rankings. Reranking scores semantic relevance.",
  chunk_count: 2,
  metadata: {
    filename: "retrieval.md",
    format: "markdown",
    size_bytes: 57,
    word_count: 8,
    char_count: 57,
  },
  chunks: [
    {
      id: "doc1_chk_0",
      document_id: "doc_1",
      content: "RRF merges dense and BM25 rankings cleanly.",
      metadata: {
        document_id: "doc_1",
        filename: "retrieval.md",
        format: "markdown",
        chunk_index: 0,
        char_start: 0,
        char_end: 43,
        token_count: 8,
        page_number: null,
        section_heading: "RRF",
      },
    },
    {
      id: "doc1_chk_1",
      document_id: "doc_1",
      content: "Cross-encoder reranking scores semantic relevance.",
      metadata: {
        document_id: "doc_1",
        filename: "retrieval.md",
        format: "markdown",
        chunk_index: 1,
        char_start: 44,
        char_end: 94,
        token_count: 7,
        page_number: null,
        section_heading: "Reranking",
      },
    },
  ],
};

describe("EvalDatasetEditor", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("authors a golden dataset with manual and corpus-picked chunk IDs and saves it", async () => {
    let savedDatasets: unknown[] = [];
    let createdPayload: Record<string, unknown> | null = null;

    const createdRecord = {
      id: "ds_golden_1",
      name: "Retrieval Smoke",
      description: "Core RRF checks",
      corpus_id: "default",
      case_count: 1,
      scope_key: "user:user_alice",
      created_by: "user_alice",
      org_id: null,
      created_at: "2026-12-13T00:00:00Z",
      updated_at: "2026-12-13T00:00:00Z",
      cases: [
        {
          id: "case_1",
          question: "How does RRF work?",
          expected_answer: "It merges dense and BM25 rankings.",
          expected_source_chunk_ids: ["manual_chk_99", "doc1_chk_0"],
          tags: ["hybrid"],
          notes: "",
        },
      ],
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/corpora")) {
        return new Response(JSON.stringify([SAMPLE_CORPUS]), { status: 200 });
      }
      if (url.includes("/api/documents?corpus_id=")) {
        return new Response(
          JSON.stringify([
            {
              id: "doc_1",
              corpus_id: "default",
              scope_key: "user:user_alice",
              created_by: "user_alice",
              org_id: null,
              chunk_count: 2,
              metadata: SAMPLE_DOC_DETAIL.metadata,
            },
          ]),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/documents/doc_1")) {
        return new Response(JSON.stringify(SAMPLE_DOC_DETAIL), { status: 200 });
      }
      if (url.includes("/api/eval-datasets") && init?.method === "GET") {
        return new Response(JSON.stringify(savedDatasets), { status: 200 });
      }
      if (url.endsWith("/api/eval-datasets") && init?.method === "POST") {
        createdPayload = JSON.parse(String(init.body)) as Record<string, unknown>;
        savedDatasets = [createdRecord];
        return new Response(JSON.stringify(createdRecord), { status: 201 });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    render(<EvalDatasetEditor />);

    await waitFor(() => {
      expect(screen.getByTestId("eval-dataset-editor")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Dataset Name"), {
      target: { value: "Retrieval Smoke" },
    });
    fireEvent.change(screen.getByLabelText("Description"), {
      target: { value: "Core RRF checks" },
    });
    fireEvent.change(screen.getByLabelText("Question"), {
      target: { value: "How does RRF work?" },
    });
    fireEvent.change(screen.getByLabelText("Expected Answer"), {
      target: { value: "It merges dense and BM25 rankings." },
    });

    fireEvent.change(screen.getByLabelText("Add chunk ID for case 1"), {
      target: { value: "manual_chk_99" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add Chunk" }));
    expect(screen.getByText("manual_chk_99")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Pick from Corpus Chunks" }));
    await waitFor(() => {
      expect(screen.getByText("doc1_chk_0")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("doc1_chk_0"));

    fireEvent.click(screen.getByRole("button", { name: "Save Dataset" }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent('Saved "Retrieval Smoke" with 1 case.');
    });

    expect(createdPayload).toMatchObject({
      name: "Retrieval Smoke",
      description: "Core RRF checks",
      corpus_id: "default",
      cases: [
        {
          question: "How does RRF work?",
          expected_answer: "It merges dense and BM25 rankings.",
          expected_source_chunk_ids: ["manual_chk_99", "doc1_chk_0"],
        },
      ],
    });
  });

  it("imports a golden dataset file and supports deleting a saved dataset", async () => {
    const importedRecord = {
      id: "ds_imported",
      name: "Imported Suite",
      description: "",
      corpus_id: "default",
      case_count: 1,
      scope_key: "user:user_alice",
      created_by: "user_alice",
      org_id: null,
      created_at: "2026-12-13T00:00:00Z",
      updated_at: "2026-12-13T00:00:00Z",
      cases: [
        {
          id: "case_imp_1",
          question: "What is BM25?",
          expected_answer: "Lexical scoring function.",
          expected_source_chunk_ids: ["doc1_chk_0"],
          tags: ["lexical"],
          notes: "Imported",
        },
      ],
    };

    let currentDatasets: unknown[] = [];

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/corpora")) {
        return new Response(JSON.stringify([SAMPLE_CORPUS]), { status: 200 });
      }
      if (url.includes("/api/documents")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/eval-datasets/import") && init?.method === "POST") {
        currentDatasets = [importedRecord];
        return new Response(JSON.stringify(importedRecord), { status: 201 });
      }
      if (url.endsWith("/api/eval-datasets/ds_imported") && init?.method === "DELETE") {
        currentDatasets = [];
        return new Response(null, { status: 204 });
      }
      if (url.includes("/api/eval-datasets") && init?.method === "GET") {
        return new Response(JSON.stringify(currentDatasets), { status: 200 });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    render(<EvalDatasetEditor />);

    const fileInput = screen.getByTestId("dataset-upload-input");
    const file = new File(
      [
        JSON.stringify({
          name: "Imported Suite",
          cases: [
            {
              question: "What is BM25?",
              expected_answer: "Lexical scoring function.",
              expected_source_chunk_ids: ["doc1_chk_0"],
            },
          ],
        }),
      ],
      "imported.json",
      { type: "application/json" }
    );

    fireEvent.change(fileInput, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent('Imported "Imported Suite" (1 case).');
    });
    expect(screen.getByDisplayValue("What is BM25?")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("Deleted golden eval dataset.");
    });

    expect(
      fetchSpy.mock.calls.some(
        ([url, init]) =>
          String(url).endsWith("/api/eval-datasets/ds_imported") && init?.method === "DELETE"
      )
    ).toBe(true);
  });
});
