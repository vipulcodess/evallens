"""Async LLM streaming clients (OpenRouter SSE + deterministic local grounded fallback)."""

import json
import re
from collections.abc import AsyncIterator, Sequence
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
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_CONTEXT_HEADER_RE = re.compile(r"^\[(\d+)\]\s*\([^)]*\)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_CHUNK_RE = re.compile(r"\S+\s*")


class LLMError(RuntimeError):
    """Raised when streaming a completion from an LLM provider fails."""


@dataclass(frozen=True)
class ChatMessage:
    """Single role-attributed chat message passed to an LLM provider."""

    role: str
    content: str


@dataclass(frozen=True)
class LLMStreamChunk:
    """Single streamed token delta or final usage payload from an LLM provider."""

    delta: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None


class LLMProvider(Protocol):
    """Async streaming chat interface implemented by OpenRouter and local backends."""

    @property
    def provider_name(self) -> str:
        """Short identifier for the active LLM backend."""
        ...

    @property
    def model_name(self) -> str:
        """Default model identifier used by this provider."""
        ...

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream text deltas and token usage for a chat completion request."""
        ...


def _parse_context_and_query(user_prompt: str) -> tuple[list[tuple[int, str]], str]:
    """Extract numbered [n] context chunks and the user question from a prompt."""
    question = ""
    context_section = user_prompt
    if "\n\nQuestion:" in user_prompt:
        before_q, after_q = user_prompt.split("\n\nQuestion:", maxsplit=1)
        context_section = before_q
        question = after_q.split("\n\nProvide a concise", maxsplit=1)[0].strip()

    chunks: list[tuple[int, str]] = []
    current_idx: int | None = None
    current_lines: list[str] = []

    for line in context_section.splitlines():
        header_match = _CONTEXT_HEADER_RE.match(line.strip())
        if header_match:
            if current_idx is not None:
                chunks.append((current_idx, "\n".join(current_lines).strip()))
            current_idx = int(header_match.group(1))
            current_lines = []
        elif current_idx is not None:
            current_lines.append(line)

    if current_idx is not None:
        chunks.append((current_idx, "\n".join(current_lines).strip()))

    return chunks, question


def _split_sentences(text: str) -> list[str]:
    """Split a chunk body into clean, non-empty sentences or heading-free lines."""
    sentences: list[str] = []
    for part in _SENTENCE_SPLIT_RE.split(text):
        cleaned = " ".join(part.strip().split())
        if not cleaned or cleaned.startswith("#"):
            continue
        sentences.append(cleaned)
    return sentences


def _format_cited_sentence(sentence: str, citation_index: int) -> str:
    """Attach an inline [n] citation marker right before terminal punctuation."""
    stripped = sentence.rstrip()
    if stripped and stripped[-1] in ".!?":
        return f"{stripped[:-1]} [{citation_index}]{stripped[-1]}"
    return f"{stripped} [{citation_index}]."


def _approximate_token_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


class LocalGroundedLLMProvider:
    """Deterministic offline grounded synthesizer emitting inline [1], [2] citations.

    Designed for local development and automated testing without external API keys.
    Selects the highest-signal sentences across retrieved chunks and streams them
    token-by-token with inline [n] provenance references.
    """

    def __init__(self, model: str = "local-grounded-v1") -> None:
        self._model = model

    @property
    def provider_name(self) -> str:
        """Identifier for the local deterministic provider."""
        return "local"

    @property
    def model_name(self) -> str:
        """Default model name for the local grounded synthesizer."""
        return self._model

    def _synthesize(self, messages: Sequence[ChatMessage]) -> str:
        user_messages = [msg.content for msg in messages if msg.role == "user"]
        if not user_messages:
            return "No query context was provided."

        chunks, question = _parse_context_and_query(user_messages[-1])
        if not chunks:
            return "I could not find any relevant context chunks to answer this question."

        raw_q_tokens = tokenize(question)
        informative_q = [tok for tok in raw_q_tokens if tok not in _STOPWORDS]
        query_terms = set(informative_q or raw_q_tokens)

        scored_sentences: list[tuple[float, int, int, str]] = []
        for rank_pos, (citation_idx, chunk_text) in enumerate(chunks):
            sentences = _split_sentences(chunk_text)
            if not sentences and chunk_text.strip():
                sentences = [" ".join(chunk_text.strip().split())]
            for sent_pos, sentence in enumerate(sentences):
                s_tokens = set(tokenize(sentence))
                matches = len(query_terms & s_tokens) if query_terms else 0
                coverage = (matches / len(query_terms)) if query_terms else 0.0
                score = coverage + (0.15 * matches) - (0.04 * rank_pos) - (0.01 * sent_pos)
                scored_sentences.append((score, citation_idx, matches, sentence))

        if not scored_sentences:
            return "The retrieved chunks did not contain readable text."

        # Pick top matching sentence from distinct chunks first so multi-chunk answers
        # naturally cite [1], [2], etc., then fill remaining slots up to 3 sentences.
        matched_only = [item for item in scored_sentences if item[2] > 0]
        pool = matched_only if matched_only else scored_sentences
        pool.sort(key=lambda item: (-item[0], item[1]))

        selected: list[tuple[int, str]] = []
        used_chunks: set[int] = set()
        used_texts: set[str] = set()

        for _score, citation_idx, _matches, sentence in pool:
            if citation_idx in used_chunks or sentence in used_texts:
                continue
            selected.append((citation_idx, sentence))
            used_chunks.add(citation_idx)
            used_texts.add(sentence)
            if len(selected) >= 3:
                break

        if len(selected) < 2:
            for _score, citation_idx, _matches, sentence in pool:
                if sentence in used_texts:
                    continue
                selected.append((citation_idx, sentence))
                used_texts.add(sentence)
                if len(selected) >= 2:
                    break

        return " ".join(
            _format_cited_sentence(sentence, citation_idx)
            for citation_idx, sentence in selected
        )

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream synthesized grounded answer word-by-word with token usage."""
        _ = (model, temperature, max_tokens)
        answer = self._synthesize(messages)
        prompt_tokens = sum(_approximate_token_count(msg.content) for msg in messages)
        completion_tokens = _approximate_token_count(answer)

        deltas = _TOKEN_CHUNK_RE.findall(answer)
        if not deltas and answer:
            deltas = [answer]

        for delta in deltas:
            yield LLMStreamChunk(delta=delta)

        yield LLMStreamChunk(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class OpenRouterLLMProvider:
    """Async OpenRouter streaming chat completions client."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-4o-mini",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty for OpenRouterLLMProvider.")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.strip().rstrip("/")
        self._timeout = timeout
        self._transport = transport

    @property
    def provider_name(self) -> str:
        """Identifier for the OpenRouter backend."""
        return "openrouter"

    @property
    def model_name(self) -> str:
        """Default OpenRouter model identifier."""
        return self._model

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream SSE deltas from OpenRouter `/chat/completions`."""
        resolved_model = (model or self._model).strip()
        if not resolved_model:
            raise ValueError("model must not be blank.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "EvalLens",
        }
        payload: dict[str, object] = {
            "model": resolved_model,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        prompt_tokens = sum(_approximate_token_count(msg.content) for msg in messages)
        emitted_text: list[str] = []
        reported_usage: tuple[int, int, int, float | None] | None = None

        try:
            async with (
                httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client,
                client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response,
            ):
                if response.status_code >= 400:
                    body_bytes = await response.aread()
                    detail = body_bytes.decode("utf-8", errors="replace").strip()
                    raise LLMError(
                        f"OpenRouter returned HTTP {response.status_code}: {detail[:300]}"
                    )

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise LLMError("OpenRouter stream emitted malformed JSON.") from exc

                    if not isinstance(chunk_json, dict):
                        raise LLMError("OpenRouter stream chunk must be a JSON object.")

                    if "error" in chunk_json and chunk_json["error"]:
                        err_obj = chunk_json["error"]
                        err_msg = (
                            err_obj.get("message", str(err_obj))
                            if isinstance(err_obj, dict)
                            else str(err_obj)
                        )
                        raise LLMError(f"OpenRouter stream error: {err_msg}")

                    usage = chunk_json.get("usage")
                    if isinstance(usage, dict):
                        p_tok = int(usage.get("prompt_tokens", 0) or 0)
                        c_tok = int(usage.get("completion_tokens", 0) or 0)
                        t_tok = int(usage.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                        raw_cost = usage.get("cost")
                        cost_usd = float(raw_cost) if isinstance(raw_cost, int | float) else None
                        reported_usage = (p_tok, c_tok, t_tok, cost_usd)

                    choices = chunk_json.get("choices")
                    if isinstance(choices, list) and choices:
                        first = choices[0]
                        if isinstance(first, dict):
                            delta_obj = first.get("delta")
                            if isinstance(delta_obj, dict):
                                content = delta_obj.get("content")
                                if isinstance(content, str) and content:
                                    emitted_text.append(content)
                                    yield LLMStreamChunk(delta=content)
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter streaming request failed: {exc}") from exc

        if reported_usage is not None:
            p_tok, c_tok, t_tok, cost_usd = reported_usage
        else:
            c_tok = _approximate_token_count("".join(emitted_text))
            p_tok = prompt_tokens
            t_tok = p_tok + c_tok
            cost_usd = None

        yield LLMStreamChunk(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            cost_usd=cost_usd,
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM streaming backend from application settings."""
    provider = settings.llm_provider.strip().lower()
    if provider == "openrouter":
        if not settings.openrouter_api_key.strip():
            raise ValueError(
                "EVALLENS_OPENROUTER_API_KEY must be set when EVALLENS_LLM_PROVIDER=openrouter."
            )
        return OpenRouterLLMProvider(
            api_key=settings.openrouter_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "auto" and settings.openrouter_api_key.strip():
        return OpenRouterLLMProvider(
            api_key=settings.openrouter_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )

    return LocalGroundedLLMProvider()
