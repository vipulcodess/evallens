"""Cross-interaction reranking providers for refining hybrid retrieval candidates."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.config import Settings
from app.services.bm25 import tokenize

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


class RerankError(RuntimeError):
    """Raised when reranking candidates fails."""


@dataclass(frozen=True)
class RerankCandidate:
    """Candidate chunk passed into a reranker."""

    chunk_id: str
    content: str
    section_heading: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class RerankResult:
    """Single reranked chunk with relevance score and 1-based rank."""

    chunk_id: str
    score: float
    rank: int


class RerankerProvider(Protocol):
    """Async interface for query-document reranking backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the active reranker model or strategy."""
        ...

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Score and re-order candidate chunks for the given query."""
        ...


def _extract_query_terms(query: str) -> tuple[list[str], list[str]]:
    """Return deduplicated informative terms and full token sequence for a query."""
    all_tokens = tokenize(query)
    if not all_tokens:
        return [], []

    non_stop = [token for token in all_tokens if token not in _STOPWORDS]
    selected = non_stop if non_stop else all_tokens
    unique_terms = list(dict.fromkeys(selected))
    return unique_terms, all_tokens


def _minimum_cover_span(doc_tokens: Sequence[str], target_terms: set[str]) -> int | None:
    """Return length of the shortest contiguous window containing all target_terms."""
    if not target_terms:
        return None
    if len(target_terms) == 1:
        term = next(iter(target_terms))
        return 1 if term in doc_tokens else None

    needed = len(target_terms)
    window_counts: Counter[str] = Counter()
    covered = 0
    best_span: int | None = None
    left = 0

    for right, token in enumerate(doc_tokens):
        if token in target_terms:
            window_counts[token] += 1
            if window_counts[token] == 1:
                covered += 1

        while covered == needed and left <= right:
            span = right - left + 1
            if best_span is None or span < best_span:
                best_span = span
            left_token = doc_tokens[left]
            if left_token in target_terms:
                window_counts[left_token] -= 1
                if window_counts[left_token] == 0:
                    covered -= 1
            left += 1

    return best_span


class LocalRerankerProvider:
    """Deterministic offline cross-interaction reranker for query-chunk pairs.

    Combines informative query-term coverage, exact/bigram phrase matching,
    minimum-span term proximity, ordered pair alignment, and section/title
    metadata overlap into a normalized [0, 1] relevance score.
    """

    def __init__(self, model_name: str = "local-cross-interaction-v1") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Identifier of the local reranking strategy."""
        return self._model_name

    def _score_candidate(
        self,
        q_terms: list[str],
        all_q_tokens: list[str],
        candidate: RerankCandidate,
    ) -> float:
        doc_tokens = tokenize(candidate.content)
        if not doc_tokens or not q_terms:
            return 0.0

        doc_token_set = set(doc_tokens)
        matched_terms = [term for term in q_terms if term in doc_token_set]
        if not matched_terms:
            return 0.0

        coverage = len(matched_terms) / len(q_terms)

        # Phrase and contiguous bigram alignment
        if len(all_q_tokens) >= 2:
            query_phrase = " ".join(all_q_tokens)
            doc_phrase = " ".join(doc_tokens)
            if query_phrase in doc_phrase:
                phrase_score = 1.0
            else:
                q_bigrams = list(zip(all_q_tokens, all_q_tokens[1:], strict=False))
                doc_bigrams = set(zip(doc_tokens, doc_tokens[1:], strict=False))
                matched_bigrams = sum(1 for bg in q_bigrams if bg in doc_bigrams)
                phrase_score = matched_bigrams / len(q_bigrams)
        else:
            phrase_score = coverage

        # Minimum-span proximity weighted by query coverage
        if len(matched_terms) >= 2:
            span = _minimum_cover_span(doc_tokens, set(matched_terms))
            tightness = (len(matched_terms) / span) if span and span > 0 else 0.0
            proximity_score = coverage * tightness
        else:
            proximity_score = coverage * 0.5

        # Relative token ordering within a local 8-token window
        if len(q_terms) >= 2:
            positions: dict[str, list[int]] = {}
            for idx, token in enumerate(doc_tokens):
                if token in doc_token_set and token in q_terms:
                    positions.setdefault(token, []).append(idx)

            ordered_pairs = 0
            total_pairs = len(q_terms) - 1
            for left_term, right_term in zip(q_terms, q_terms[1:], strict=False):
                left_pos = positions.get(left_term, [])
                right_pos = positions.get(right_term, [])
                if any(0 < r_idx - l_idx <= 8 for l_idx in left_pos for r_idx in right_pos):
                    ordered_pairs += 1
            order_score = ordered_pairs / total_pairs
        else:
            order_score = coverage

        # Structural heading / title alignment
        heading_text = f"{candidate.section_heading or ''} {candidate.title or ''}".strip()
        if heading_text:
            heading_tokens = set(tokenize(heading_text))
            heading_matches = sum(1 for term in q_terms if term in heading_tokens)
            heading_score = heading_matches / len(q_terms)
        else:
            heading_score = 0.0

        score = (
            0.35 * coverage
            + 0.25 * phrase_score
            + 0.25 * proximity_score
            + 0.10 * order_score
            + 0.05 * heading_score
        )
        return min(1.0, max(0.0, score))

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Score and re-order candidate chunks using local cross-interaction signals."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be blank.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not candidates:
            return []

        q_terms, all_q_tokens = _extract_query_terms(clean_query)
        scored: list[tuple[int, str, float]] = [
            (
                idx,
                candidate.chunk_id,
                self._score_candidate(q_terms, all_q_tokens, candidate),
            )
            for idx, candidate in enumerate(candidates)
        ]

        # Break exact ties deterministically by original candidate rank (idx)
        scored.sort(key=lambda item: (-item[2], item[0]))
        if top_k is not None:
            scored = scored[:top_k]

        return [
            RerankResult(chunk_id=chunk_id, score=score, rank=rank)
            for rank, (_idx, chunk_id, score) in enumerate(scored, start=1)
        ]


class HttpRerankerProvider:
    """Async HTTP reranker client compatible with Cohere/Jina/TEI /rerank endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "rerank-v3.5",
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty for HttpRerankerProvider.")
        if not base_url.strip():
            raise ValueError("base_url must not be empty for HttpRerankerProvider.")
        self._api_key = api_key.strip()
        self._base_url = base_url.strip().rstrip("/")
        self._model = model
        self._timeout = timeout
        self._transport = transport

    @property
    def model_name(self) -> str:
        """Configured remote reranker model identifier."""
        return self._model

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Call the configured /rerank endpoint and return sorted RerankResult items."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be blank.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not candidates:
            return []

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model,
            "query": clean_query,
            "documents": [candidate.content for candidate in candidates],
            "top_n": min(top_k, len(candidates)) if top_k is not None else len(candidates),
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    f"{self._base_url}/rerank",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RerankError(f"Rerank request failed: {exc}") from exc

        try:
            body = response.json()
        except ValueError as exc:
            raise RerankError("Rerank response was not valid JSON.") from exc

        raw_results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(raw_results, list):
            raise RerankError("Unexpected rerank response payload shape.")

        parsed: list[tuple[int, str, float]] = []
        seen_indices: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict) or "index" not in item:
                raise RerankError("Rerank response item missing index.")
            idx = item["index"]
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or idx < 0
                or idx >= len(candidates)
            ):
                raise RerankError(f"Rerank response returned out-of-range index: {idx}")
            if idx in seen_indices:
                continue
            seen_indices.add(idx)

            raw_score = item.get("relevance_score", item.get("score"))
            if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
                raise RerankError("Rerank response item missing numeric score.")
            parsed.append((idx, candidates[idx].chunk_id, float(raw_score)))

        parsed.sort(key=lambda entry: (-entry[2], entry[0]))
        if top_k is not None:
            parsed = parsed[:top_k]

        return [
            RerankResult(chunk_id=chunk_id, score=score, rank=rank)
            for rank, (_idx, chunk_id, score) in enumerate(parsed, start=1)
        ]


def build_reranker_provider(settings: Settings) -> RerankerProvider | None:
    """Instantiate the configured reranker backend from application settings."""
    if not settings.rerank_enabled:
        return None

    provider = settings.rerank_provider.strip().lower()
    if provider in {"none", "off", "disabled"}:
        return None
    if provider == "http" and settings.rerank_api_key.strip() and settings.rerank_base_url.strip():
        return HttpRerankerProvider(
            api_key=settings.rerank_api_key,
            base_url=settings.rerank_base_url,
            model=settings.rerank_model,
        )
    return LocalRerankerProvider()
