"""Prompt construction and inline [1], [2] citation parsing for grounded RAG."""

import re
from collections.abc import Sequence

from app.models.query import CitationSource, CitationSpan
from app.services.llm import ChatMessage

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

_SYSTEM_PROMPT = (
    "You are EvalLens, a precise, citation-grounded research assistant.\n"
    "Answer the user's question using ONLY the numbered context chunks provided.\n"
    "Rules:\n"
    "1. Cite every factual statement inline using bracketed source numbers like [1] or [2].\n"
    "2. Only use citation numbers that appear in the provided context chunks.\n"
    "3. Place citations directly after the claim they support (e.g., 'RRF merges rankings [1].').\n"
    "4. If the context does not contain enough information, clearly state what is missing "
    "without guessing or fabricating citations."
)


def format_context_block(sources: Sequence[CitationSource]) -> str:
    """Format retrieved chunks into numbered [1], [2] context blocks for the LLM."""
    blocks: list[str] = []
    for source in sources:
        meta_parts = [f"file={source.filename}", f"chunk_id={source.chunk_id}"]
        if source.section_heading:
            meta_parts.append(f"section={source.section_heading}")
        if source.page_number is not None:
            meta_parts.append(f"page={source.page_number}")
        header = f"[{source.citation_index}] ({', '.join(meta_parts)})"
        blocks.append(f"{header}\n{source.content.strip()}")
    return "\n\n".join(blocks)


def build_citation_prompt(
    query: str,
    sources: Sequence[CitationSource],
) -> list[ChatMessage]:
    """Build system and user messages instructing the model to emit inline [n] citations."""
    context_text = format_context_block(sources)
    user_content = (
        f"Context chunks:\n{context_text}\n\n"
        f"Question: {query.strip()}\n\n"
        "Provide a concise, grounded answer with inline [1], [2] citations."
    )
    return [
        ChatMessage(role="system", content=_SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_content),
    ]


def extract_citations(
    answer: str,
    sources: Sequence[CitationSource],
) -> tuple[list[CitationSpan], list[int], list[int]]:
    """Parse inline [1], [2] markers from generated text and map them to retrieved chunks.

    Returns (spans, cited_indices, invalid_indices) where indices preserve first-seen order.
    """
    source_by_index = {source.citation_index: source for source in sources}
    spans: list[CitationSpan] = []
    cited_indices: list[int] = []
    invalid_indices: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()

    for match in _CITATION_GROUP_RE.finditer(answer):
        marker = match.group(0)
        start_char = match.start()
        end_char = match.end()
        raw_numbers = [part.strip() for part in match.group(1).split(",")]

        for raw_num in raw_numbers:
            if not raw_num:
                continue
            idx = int(raw_num)
            source = source_by_index.get(idx)
            if source is None:
                if idx not in seen_invalid:
                    seen_invalid.add(idx)
                    invalid_indices.append(idx)
                continue

            spans.append(
                CitationSpan(
                    citation_index=idx,
                    chunk_id=source.chunk_id,
                    document_id=source.document_id,
                    start_char=start_char,
                    end_char=end_char,
                    marker=marker,
                )
            )
            if idx not in seen_valid:
                seen_valid.add(idx)
                cited_indices.append(idx)

    return spans, cited_indices, invalid_indices
