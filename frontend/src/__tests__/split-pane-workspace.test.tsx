import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SplitPaneWorkspace } from "@/components/SplitPaneWorkspace";

vi.mock("@clerk/nextjs", () => ({
  useAuth: () => ({
    isLoaded: true,
    isSignedIn: true,
    userId: "user_alice",
    orgId: null,
    getToken: vi.fn().mockResolvedValue("tok_test"),
  }),
}));

function makeSseResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(frame));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

const DOC_1_DETAIL = {
  id: "doc_1",
  corpus_id: "default",
  scope_key: "user:user_alice",
  created_by: "user_alice",
  org_id: null,
  raw_text: "Hybrid search combines dense embeddings with BM25 lexical scoring.",
  chunk_count: 1,
  metadata: {
    filename: "retrieval.md",
    format: "markdown",
    size_bytes: 66,
    word_count: 9,
    char_count: 66,
    title: "Retrieval Architecture",
  },
  chunks: [
    {
      id: "chunk_1",
      document_id: "doc_1",
      content: "Hybrid search combines dense embeddings with BM25 lexical scoring.",
      metadata: {
        document_id: "doc_1",
        filename: "retrieval.md",
        format: "markdown",
        chunk_index: 0,
        char_start: 0,
        char_end: 66,
        token_count: 11,
        page_number: null,
        section_heading: "Hybrid Search",
      },
    },
  ],
};

const DOC_2_DETAIL = {
  id: "doc_2",
  corpus_id: "default",
  scope_key: "user:user_alice",
  created_by: "user_alice",
  org_id: null,
  raw_text: "Introduction text.\n\nReciprocal Rank Fusion (RRF) merges candidate rankings cleanly.",
  chunk_count: 2,
  metadata: {
    filename: "fusion.pdf",
    format: "pdf",
    size_bytes: 84,
    word_count: 11,
    char_count: 84,
    title: "Fusion Paper",
  },
  chunks: [
    {
      id: "chunk_2a",
      document_id: "doc_2",
      content: "Introduction text.",
      metadata: {
        document_id: "doc_2",
        filename: "fusion.pdf",
        format: "pdf",
        chunk_index: 0,
        char_start: 0,
        char_end: 18,
        token_count: 3,
        page_number: 1,
        section_heading: "Intro",
      },
    },
    {
      id: "chunk_2b",
      document_id: "doc_2",
      content: "Reciprocal Rank Fusion (RRF) merges candidate rankings cleanly.",
      metadata: {
        document_id: "doc_2",
        filename: "fusion.pdf",
        format: "pdf",
        chunk_index: 1,
        char_start: 20,
        char_end: 83,
        token_count: 10,
        page_number: 2,
        section_heading: "RRF",
      },
    },
  ],
};

describe("SplitPaneWorkspace", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("streams citation-grounded Q&A and highlights source chunks on citation badge click", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/corpora")) {
        return new Response(
          JSON.stringify([
            {
              id: "default",
              name: "Default Corpus",
              description: "",
              scope_key: "user:user_alice",
              created_by: "user_alice",
              org_id: null,
              document_count: 2,
              chunk_count: 3,
              created_at: "2026-12-12T00:00:00Z",
            },
          ]),
          { status: 200 }
        );
      }
      if (url.includes("/api/documents") && !url.includes("/api/documents/")) {
        return new Response(
          JSON.stringify([
            {
              id: "doc_1",
              corpus_id: "default",
              scope_key: "user:user_alice",
              created_by: "user_alice",
              org_id: null,
              chunk_count: 1,
              metadata: DOC_1_DETAIL.metadata,
            },
            {
              id: "doc_2",
              corpus_id: "default",
              scope_key: "user:user_alice",
              created_by: "user_alice",
              org_id: null,
              chunk_count: 2,
              metadata: DOC_2_DETAIL.metadata,
            },
          ]),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/documents/doc_1")) {
        return new Response(JSON.stringify(DOC_1_DETAIL), { status: 200 });
      }
      if (url.endsWith("/api/documents/doc_2")) {
        return new Response(JSON.stringify(DOC_2_DETAIL), { status: 200 });
      }
      if (url.endsWith("/api/query") && init?.method === "POST") {
        const sourcesEvent = {
          query: "How does fusion work?",
          corpus_id: null,
          reranked: true,
          reranker_model: "local",
          sources: [
            {
              citation_index: 1,
              chunk_id: "chunk_1",
              document_id: "doc_1",
              filename: "retrieval.md",
              content: DOC_1_DETAIL.chunks[0].content,
              char_start: 0,
              char_end: 66,
              page_number: null,
              section_heading: "Hybrid Search",
              rrf_score: 0.031,
              rerank_score: 0.88,
              dense_score: 0.8,
              bm25_score: 3.1,
            },
            {
              citation_index: 2,
              chunk_id: "chunk_2b",
              document_id: "doc_2",
              filename: "fusion.pdf",
              content: DOC_2_DETAIL.chunks[1].content,
              char_start: 20,
              char_end: 83,
              page_number: 2,
              section_heading: "RRF",
              rrf_score: 0.033,
              rerank_score: 0.95,
              dense_score: 0.9,
              bm25_score: 4.5,
            },
          ],
        };
        const answer = "Hybrid search combines dense and BM25 [1], and RRF merges rankings [2].";
        return makeSseResponse([
          `event: sources\ndata: ${JSON.stringify(sourcesEvent)}\n\n`,
          `event: token\ndata: ${JSON.stringify({ delta: answer })}\n\n`,
          `event: citations\ndata: ${JSON.stringify({
            answer,
            citations: [],
            cited_indices: [1, 2],
            invalid_indices: [],
          })}\n\n`,
          `event: done\ndata: ${JSON.stringify({
            model: "local-grounded",
            provider: "local",
            usage: { prompt_tokens: 30, completion_tokens: 15, total_tokens: 45, latency_ms: 21.4 },
          })}\n\n`,
        ]);
      }
      return new Response(JSON.stringify({ detail: "Unexpected route" }), { status: 404 });
    });

    render(<SplitPaneWorkspace />);

    expect(screen.getByTestId("qa-pane")).toBeInTheDocument();
    expect(screen.getByTestId("document-viewer-pane")).toBeInTheDocument();

    // Wait for first document chunks to load in the right pane.
    await waitFor(() => {
      expect(screen.getByTestId("chunk-card-chunk_1")).toBeInTheDocument();
    });
    expect(screen.getByTestId("chunk-card-chunk_1")).toHaveAttribute("data-highlighted", "false");

    // Submit a question in the left pane.
    const input = screen.getByLabelText("Ask a question");
    fireEvent.change(input, { target: { value: "How does fusion work?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    await waitFor(() => {
      expect(screen.getByTestId("citation-badge-1")).toBeInTheDocument();
      expect(screen.getByTestId("citation-badge-2")).toBeInTheDocument();
    });

    // Click citation [2], which lives in doc_2 (chunk_2b).
    fireEvent.click(screen.getByTestId("citation-badge-2"));

    await waitFor(() => {
      expect(screen.getByTestId("chunk-card-chunk_2b")).toHaveAttribute("data-highlighted", "true");
    });
    expect(screen.getByTestId("chunk-card-chunk_2a")).toHaveAttribute("data-highlighted", "false");
    expect(screen.getByTestId("active-citation-banner")).toHaveTextContent("[2]");
    expect(screen.getByTestId("active-citation-banner")).toHaveTextContent("fusion.pdf");

    // Switch to Full Text view and verify exact source span is highlighted in <mark>.
    fireEvent.click(screen.getByRole("button", { name: "Full Text" }));
    expect(screen.getByTestId("highlighted-source-span")).toHaveTextContent(
      "Reciprocal Rank Fusion (RRF) merges candidate rankings cleanly."
    );
  });

  it("ingests an uploaded file and displays its chunks in the Document Viewer", async () => {
    const uploadedDoc = {
      id: "doc_uploaded",
      corpus_id: "default",
      scope_key: "user:user_alice",
      created_by: "user_alice",
      org_id: null,
      raw_text: "Uploaded RAG benchmark specification.",
      chunk_count: 1,
      metadata: {
        filename: "spec.txt",
        format: "txt",
        size_bytes: 37,
        word_count: 4,
        char_count: 37,
      },
      chunks: [
        {
          id: "chunk_up_1",
          document_id: "doc_uploaded",
          content: "Uploaded RAG benchmark specification.",
          metadata: {
            document_id: "doc_uploaded",
            filename: "spec.txt",
            format: "txt",
            chunk_index: 0,
            char_start: 0,
            char_end: 37,
            token_count: 5,
            page_number: null,
            section_heading: null,
          },
        },
      ],
    };

    let hasUploaded = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/corpora")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/documents/ingest") && init?.method === "POST") {
        hasUploaded = true;
        return new Response(JSON.stringify(uploadedDoc), { status: 201 });
      }
      if (url.endsWith("/api/documents/doc_uploaded")) {
        return new Response(JSON.stringify(uploadedDoc), { status: 200 });
      }
      if (url.endsWith("/api/documents")) {
        return new Response(
          JSON.stringify(
            hasUploaded
              ? [
                  {
                    id: uploadedDoc.id,
                    corpus_id: uploadedDoc.corpus_id,
                    scope_key: uploadedDoc.scope_key,
                    created_by: uploadedDoc.created_by,
                    org_id: uploadedDoc.org_id,
                    chunk_count: 1,
                    metadata: uploadedDoc.metadata,
                  },
                ]
              : []
          ),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({}), { status: 200 });
    });

    render(<SplitPaneWorkspace />);

    await waitFor(() => {
      expect(screen.getByText("No documents indexed yet")).toBeInTheDocument();
    });

    const uploadInput = screen.getByTestId("document-upload-input");
    const file = new File(["Uploaded RAG benchmark specification."], "spec.txt", {
      type: "text/plain",
    });
    fireEvent.change(uploadInput, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByTestId("chunk-card-chunk_up_1")).toBeInTheDocument();
    });
    expect(screen.getByTestId("doc-tab-doc_uploaded")).toHaveTextContent("spec.txt");
  });
});
