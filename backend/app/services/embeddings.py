"""Dense vector embedding providers and cosine similarity helpers."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from app.config import Settings

_WORD_RE = re.compile(r"[a-z0-9]+")


class EmbeddingError(RuntimeError):
    """Raised when generating embeddings fails."""


class EmbeddingProvider(Protocol):
    """Async interface for dense text embedding backends."""

    @property
    def dimensions(self) -> int:
        """Dimensionality of output vectors."""
        ...

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunk texts."""
        ...

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of a vector (or zero vector if norm is 0)."""
    norm = math.sqrt(math.fsum(val * val for val in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [val / norm for val in vector]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}."
        )
    if not vec_a:
        return 0.0

    dot = math.fsum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LocalDenseEmbeddingProvider:
    """Deterministic offline dense embedder using signed multi-granularity feature hashing.

    Combines word unigrams, word bigrams, and subword character n-grams (3-4 chars)
    into an L2-normalized dense vector so morphological variants and lexical overlap
    produce smooth cosine similarity without external API or ML model downloads.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be >= 16.")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        """Dimensionality of generated dense vectors."""
        return self._dimensions

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        bucket = value % self._dimensions
        sign = 1.0 if ((value >> 32) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> list[float]:
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return [0.0] * self._dimensions

        vec = [0.0] * self._dimensions
        for token in tokens:
            bucket, sign = self._hash_feature(f"w:{token}")
            vec[bucket] += sign * 1.0

            if len(token) >= 3:
                for n in (3, 4):
                    if len(token) < n:
                        continue
                    for idx in range(len(token) - n + 1):
                        gram = token[idx : idx + n]
                        c_bucket, c_sign = self._hash_feature(f"c{n}:{gram}")
                        vec[c_bucket] += c_sign * 0.35

        for left, right in zip(tokens, tokens[1:], strict=False):
            b_bucket, b_sign = self._hash_feature(f"b:{left}_{right}")
            vec[b_bucket] += b_sign * 0.7

        return l2_normalize(vec)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts into normalized dense vectors."""
        return [self._embed_one(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a normalized dense vector."""
        return self._embed_one(query)


class OpenRouterEmbeddingProvider:
    """Async OpenRouter / OpenAI-compatible HTTP embeddings client."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/text-embedding-3-small",
        base_url: str = "https://openrouter.ai/api/v1",
        dimensions: int = 1536,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty for OpenRouterEmbeddingProvider.")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimensions = dimensions
        self._timeout = timeout
        self._transport = transport

    @property
    def dimensions(self) -> int:
        """Expected embedding vector dimensionality."""
        return self._dimensions

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Call the configured /embeddings endpoint for a batch of texts."""
        if not texts:
            return []

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "input": list(texts),
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    f"{self._base_url}/embeddings",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc

        body = response.json()
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("Unexpected embeddings response payload shape.")

        sorted_items = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors: list[list[float]] = []
        for item in sorted_items:
            raw_vec = item.get("embedding")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise EmbeddingError("Embedding response item missing numeric vector.")
            vectors.append(l2_normalize([float(x) for x in raw_vec]))

        self._dimensions = len(vectors[0])
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string via the remote embeddings endpoint."""
        vectors = await self.embed_texts([query])
        return vectors[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding backend from application settings."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "openrouter" and settings.openrouter_api_key.strip():
        return OpenRouterEmbeddingProvider(
            api_key=settings.openrouter_api_key,
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            dimensions=settings.embedding_dimensions,
        )
    return LocalDenseEmbeddingProvider(dimensions=settings.embedding_dimensions)
