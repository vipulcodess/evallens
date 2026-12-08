"""Pure-Python Okapi BM25 lexical scoring index over document chunks."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from app.models.document import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens for BM25 lexical matching."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class BM25Hit:
    """Single lexical match scored by Okapi BM25."""

    chunk_id: str
    score: float
    rank: int
    matched_terms: tuple[str, ...]


class BM25Index:
    """In-memory Okapi BM25 index supporting fast lexical scoring over chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be >= 0.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0.")

        self._k1 = k1
        self._b = b
        self._doc_ids: list[str] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Index":
        """Build a BM25 index from a sequence of document chunks."""
        index = cls(k1=k1, b=b)
        index.build(chunks)
        return index

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._doc_ids)

    def build(self, chunks: Sequence[DocumentChunk]) -> None:
        """Index the provided chunks, replacing any prior index state."""
        self._doc_ids = []
        self._doc_tf = []
        self._doc_len = []
        self._df = Counter()

        total_length = 0
        for chunk in chunks:
            tokens = tokenize(chunk.content)
            tf = Counter(tokens)
            self._doc_ids.append(chunk.id)
            self._doc_tf.append(tf)
            doc_len = len(tokens)
            self._doc_len.append(doc_len)
            total_length += doc_len
            for term in tf:
                self._df[term] += 1

        self._avgdl = total_length / len(chunks) if chunks else 0.0

    def idf(self, term: str) -> float:
        """Compute non-negative Robertson-Sparck Jones IDF for a term."""
        n_docs = len(self._doc_ids)
        if n_docs == 0:
            return 0.0
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int | None = None) -> list[BM25Hit]:
        """Score and rank indexed chunks matching the query."""
        if not self._doc_ids or self._avgdl == 0.0:
            return []

        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []

        term_idfs = {term: self.idf(term) for term in query_terms}
        active_terms = [term for term in query_terms if term_idfs[term] > 0.0]
        if not active_terms:
            return []

        scored: list[tuple[str, float, tuple[str, ...]]] = []
        for idx, chunk_id in enumerate(self._doc_ids):
            tf = self._doc_tf[idx]
            doc_len = self._doc_len[idx]
            norm_factor = 1.0 - self._b + self._b * (doc_len / self._avgdl)

            score = 0.0
            matched: list[str] = []
            for term in active_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                matched.append(term)
                numerator = freq * (self._k1 + 1.0)
                denominator = freq + self._k1 * norm_factor
                score += term_idfs[term] * (numerator / denominator)

            if score > 0.0:
                scored.append((chunk_id, score, tuple(matched)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None:
            scored = scored[:top_k]

        return [
            BM25Hit(chunk_id=chunk_id, score=score, rank=rank, matched_terms=matched)
            for rank, (chunk_id, score, matched) in enumerate(scored, start=1)
        ]
