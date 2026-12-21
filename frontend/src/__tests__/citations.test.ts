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

  it("handles boundary citations, adjacent markers, mixed validity, and unique keys", () => {
    const sources = [makeSource(1), makeSource(2)];
    const segments = parseCitationSegments(
      "[1] opens [2 , 99 , 1] and [foo] [1.2] [ 1 ] [link](https://example.com) end [1][2]",
      sources
    );

    const citations = segments.filter((segment) => segment.kind === "citation");
    expect(
      citations.map((item) => [item.citationIndex, item.isValid, item.label])
    ).toEqual([
      [1, true, "[1]"],
      [2, true, "[2]"],
      [99, false, "[99]"],
      [1, true, "[1]"],
      [1, true, "[1]"],
      [2, true, "[2]"],
    ]);

    const keys = segments.map((segment) => segment.key);
    expect(new Set(keys).size).toBe(keys.length);

    const textOnly = segments
      .filter((segment) => segment.kind === "text")
      .map((segment) => segment.text)
      .join("");
    expect(textOnly).toContain("[foo] [1.2] [ 1 ] [link](https://example.com)");
  });

  it("returns a single text segment when no citation markers are present", () => {
    const segments = parseCitationSegments("No citations here.", [makeSource(1)]);
    expect(segments).toEqual([
      {
        kind: "text",
        key: "text-0",
        text: "No citations here.",
      },
    ]);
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

  it("clamps out-of-bounds offsets and handles inverted spans with fallback", () => {
    const rawText = "Alpha Beta Gamma";
    expect(splitHighlightedText(rawText, -10, 5)).toEqual({
      before: "",
      match: "Alpha",
      after: " Beta Gamma",
    });
    expect(splitHighlightedText(rawText, 6, 999)).toEqual({
      before: "Alpha ",
      match: "Beta Gamma",
      after: "",
    });
    expect(splitHighlightedText(rawText, 12, 4, "Beta")).toEqual({
      before: "Alpha ",
      match: "Beta",
      after: " Gamma",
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

  it("returns null when raw text is empty, fallback is blank, or span cannot be resolved", () => {
    expect(splitHighlightedText("", 0, 10)).toBeNull();
    expect(splitHighlightedText("Some text", 5, 5, "   ")).toBeNull();
    expect(splitHighlightedText("Some text", 5, 5, "missing")).toBeNull();
  });
});
