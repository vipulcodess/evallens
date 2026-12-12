import { describe, expect, it } from "vitest";
import type { CitationSource } from "@/lib/api";
import { parseCitationSegments, splitHighlightedText } from "@/lib/citations";

function makeSource(index: number, overrides: Partial<CitationSource> = {}): CitationSource {
  return {
    citation_index: index,
    chunk_id: `chunk_${index}`,
    document_id: `doc_${index}`,
    filename: `doc_${index}.md`,
    content: `Source content ${index}`,
    char_start: 0,
    char_end: 16,
    page_number: null,
    section_heading: "Overview",
    rrf_score: 0.03,
    rerank_score: 0.9,
    dense_score: 0.8,
    bm25_score: 4.2,
    ...overrides,
  };
}

describe("parseCitationSegments", () => {
  it("parses single and grouped inline citations into interactive segments", () => {
    const sources = [makeSource(1), makeSource(2)];
    const segments = parseCitationSegments(
      "RRF merges dense and BM25 rankings [1]. Reranking refines ordering [1, 2] before output [9].",
      sources
    );

    const citations = segments.filter((segment) => segment.kind === "citation");
    expect(citations).toHaveLength(4);
    expect(citations.map((item) => [item.citationIndex, item.isValid])).toEqual([
      [1, true],
      [1, true],
      [2, true],
      [9, false],
    ]);
    expect(citations[0]?.source?.chunk_id).toBe("chunk_1");
    expect(citations[2]?.source?.chunk_id).toBe("chunk_2");
    expect(citations[3]?.source).toBeNull();
  });

  it("returns an empty array for empty text", () => {
    expect(parseCitationSegments("", [makeSource(1)])).toEqual([]);
  });
});

describe("splitHighlightedText", () => {
  it("slices raw text using char_start and char_end offsets", () => {
    const rawText = "Header\nHybrid search merges dense and BM25 scores.\nFooter";
    const start = rawText.indexOf("Hybrid search");
    const end = start + "Hybrid search merges dense and BM25 scores.".length;

    expect(splitHighlightedText(rawText, start, end)).toEqual({
      before: "Header\n",
      match: "Hybrid search merges dense and BM25 scores.",
      after: "\nFooter",
    });
  });

  it("falls back to snippet search when offsets are empty or zeroed", () => {
    const rawText = "First sentence. Target citation passage here. Last sentence.";
    expect(splitHighlightedText(rawText, 0, 0, "Target citation passage here.")).toEqual({
      before: "First sentence. ",
      match: "Target citation passage here.",
      after: " Last sentence.",
    });
  });

  it("returns null when raw text is empty or span cannot be resolved", () => {
    expect(splitHighlightedText("", 0, 10)).toBeNull();
    expect(splitHighlightedText("Some text", 5, 5, "missing")).toBeNull();
  });
});
