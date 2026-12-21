import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CitationText } from "@/components/CitationText";
import type { CitationSource } from "@/lib/api";

function makeSource(index: number): CitationSource {
  return {
    citation_index: index,
    chunk_id: `chunk_${index}`,
    document_id: `doc_${index}`,
    filename: `guide_${index}.md`,
    content: `Excerpt ${index}`,
    char_start: 0,
    char_end: 9,
    page_number: index,
    section_heading: `Section ${index}`,
    rrf_score: 0.03,
    rerank_score: 0.9,
    dense_score: 0.85,
    bm25_score: 3.1,
  };
}

describe("CitationText", () => {
  it("renders valid clickable citation badges, active state, and invalid marker badges", () => {
    const sources = [makeSource(1), makeSource(2)];
    const onSelectCitation = vi.fn();

    render(
      <CitationText
        text="Hybrid search combines dense and BM25 [1, 2] while ignoring [9]."
        sources={sources}
        activeCitationIndex={1}
        onSelectCitation={onSelectCitation}
      />
    );

    const badge1 = screen.getByTestId("citation-badge-1");
    const badge2 = screen.getByTestId("citation-badge-2");
    expect(badge1).toHaveAttribute("aria-pressed", "true");
    expect(badge2).toHaveAttribute("aria-pressed", "false");

    const invalidBadge = screen.getByText("[9]");
    expect(invalidBadge).toHaveAttribute("data-invalid-citation", "true");
    expect(invalidBadge.tagName).toBe("SPAN");

    fireEvent.click(badge2);
    expect(onSelectCitation).toHaveBeenCalledTimes(1);
    expect(onSelectCitation).toHaveBeenCalledWith(sources[1]);
  });
});
