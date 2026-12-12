"use client";

import type { CitationSource } from "@/lib/api";
import { parseCitationSegments } from "@/lib/citations";

interface CitationTextProps {
  text: string;
  sources: readonly CitationSource[];
  activeCitationIndex: number | null;
  onSelectCitation: (source: CitationSource) => void;
}

export function CitationText({
  text,
  sources,
  activeCitationIndex,
  onSelectCitation,
}: CitationTextProps) {
  const segments = parseCitationSegments(text, sources);

  return (
    <div className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-200">
      {segments.map((segment) => {
        if (segment.kind === "text") {
          return <span key={segment.key}>{segment.text}</span>;
        }

        if (!segment.isValid || !segment.source) {
          return (
            <span
              key={segment.key}
              data-invalid-citation="true"
              title={`Unresolved citation ${segment.label}`}
              className="mx-0.5 inline-flex items-center rounded border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 font-mono text-[11px] font-medium text-rose-300"
            >
              {segment.label}
            </span>
          );
        }

        const isActive = activeCitationIndex === segment.citationIndex;
        const source = segment.source;
        const locationParts = [source.filename];
        if (source.section_heading) {
          locationParts.push(source.section_heading);
        }
        if (source.page_number !== null) {
          locationParts.push(`p.${source.page_number}`);
        }

        return (
          <button
            key={segment.key}
            type="button"
            data-testid={`citation-badge-${segment.citationIndex}`}
            aria-pressed={isActive}
            aria-label={`Inspect citation ${segment.citationIndex} from ${locationParts.join(" — ")}`}
            title={locationParts.join(" · ")}
            onClick={() => onSelectCitation(source)}
            className={
              isActive
                ? "mx-0.5 inline-flex cursor-pointer items-center rounded border border-amber-400 bg-amber-400/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-amber-200 ring-2 ring-amber-400/40 transition"
                : "mx-0.5 inline-flex cursor-pointer items-center rounded border border-indigo-400/40 bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-200 transition hover:border-indigo-300 hover:bg-indigo-500/30"
            }
          >
            {segment.label}
          </button>
        );
      })}
    </div>
  );
}
