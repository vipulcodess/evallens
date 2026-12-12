import type { CitationSource } from "@/lib/api";

export type AnswerSegment =
  | {
      kind: "text";
      key: string;
      text: string;
    }
  | {
      kind: "citation";
      key: string;
      citationIndex: number;
      label: string;
      source: CitationSource | null;
      isValid: boolean;
    };

export interface HighlightedTextParts {
  before: string;
  match: string;
  after: string;
}

const CITATION_GROUP_PATTERN = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

/**
 * Split generated answer text into plain text segments and interactive [n] citation badges.
 */
export function parseCitationSegments(
  text: string,
  sources: readonly CitationSource[]
): AnswerSegment[] {
  if (!text) {
    return [];
  }

  const sourceByIndex = new Map<number, CitationSource>();
  for (const source of sources) {
    sourceByIndex.set(source.citation_index, source);
  }

  const segments: AnswerSegment[] = [];
  let cursor = 0;
  let segmentCounter = 0;

  for (const match of text.matchAll(CITATION_GROUP_PATTERN)) {
    const matchStart = match.index ?? 0;
    const rawGroup = match[0];
    const inner = match[1] ?? "";

    if (matchStart > cursor) {
      segments.push({
        kind: "text",
        key: `text-${segmentCounter++}`,
        text: text.slice(cursor, matchStart),
      });
    }

    const parts = inner
      .split(",")
      .map((part) => part.trim())
      .filter((part) => part.length > 0);

    for (const part of parts) {
      const citationIndex = Number.parseInt(part, 10);
      const source = sourceByIndex.get(citationIndex) ?? null;
      segments.push({
        kind: "citation",
        key: `cite-${segmentCounter++}-${citationIndex}`,
        citationIndex,
        label: `[${citationIndex}]`,
        source,
        isValid: source !== null,
      });
    }

    cursor = matchStart + rawGroup.length;
  }

  if (cursor < text.length) {
    segments.push({
      kind: "text",
      key: `text-${segmentCounter++}`,
      text: text.slice(cursor),
    });
  }

  return segments;
}

/**
 * Slice a document's raw_text into before/match/after parts around a cited chunk span.
 */
export function splitHighlightedText(
  rawText: string,
  charStart: number,
  charEnd: number,
  fallbackSnippet?: string
): HighlightedTextParts | null {
  if (!rawText) {
    return null;
  }

  const clampedStart = Math.max(0, Math.min(charStart, rawText.length));
  const clampedEnd = Math.max(clampedStart, Math.min(charEnd, rawText.length));

  if (clampedEnd > clampedStart) {
    return {
      before: rawText.slice(0, clampedStart),
      match: rawText.slice(clampedStart, clampedEnd),
      after: rawText.slice(clampedEnd),
    };
  }

  if (fallbackSnippet && fallbackSnippet.trim()) {
    const idx = rawText.indexOf(fallbackSnippet);
    if (idx !== -1) {
      return {
        before: rawText.slice(0, idx),
        match: rawText.slice(idx, idx + fallbackSnippet.length),
        after: rawText.slice(idx + fallbackSnippet.length),
      };
    }
  }

  return null;
}
