"""LLM-as-a-judge evaluation metrics: Faithfulness, Answer Relevance, and Context Recall."""

import asyncio
import json
import re
import time
from collections.abc import Sequence
from typing import Protocol

from app.config import Settings
from app.models.eval_run import EvalCaseJudgeResult, JudgeMetricDetail
from app.services.bm25 import tokenize
from app.services.llm import ChatMessage, LLMError, LLMProvider, OpenRouterLLMProvider

_CITATION_MARKER_RE = re.compile(r"\[\d+\]")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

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
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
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
        "will",
        "with",
    }
)

_ABSTENTION_PHRASES = (
    "could not find any relevant",
    "no relevant chunks",
    "cannot answer based on the provided",
    "not enough information in the provided",
    "insufficient context",
)


class EvalJudgeError(RuntimeError):
    """Raised when an LLM-as-a-judge evaluation call or response parse fails."""


class EvalJudge(Protocol):
    """Interface for scoring RAG cases on Faithfulness, Answer Relevance, and Context Recall."""

    @property
    def provider_name(self) -> str:
        """Identifier for the active judge backend."""
        ...

    @property
    def model_name(self) -> str:
        """Default judge model identifier."""
        ...

    async def evaluate_case(
        self,
        *,
        question: str,
        generated_answer: str,
        expected_answer: str,
        contexts: Sequence[str],
        judge_model: str | None = None,
    ) -> EvalCaseJudgeResult:
        """Evaluate one RAG case and return Faithfulness, Relevance, and Context Recall."""
        ...


def _strip_citations(text: str) -> str:
    return " ".join(_CITATION_MARKER_RE.sub("", text).split()).strip()


def _is_abstention(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def _clamp_score(raw: object, *, default: float = 0.0) -> float:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, int | float):
        return round(max(0.0, min(1.0, float(raw))), 4)
    if isinstance(raw, str):
        try:
            return round(max(0.0, min(1.0, float(raw.strip()))), 4)
        except ValueError:
            return default
    return default


def _extract_json_object(raw_text: str) -> dict[str, object]:
    """Parse a JSON object from raw LLM judge output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise EvalJudgeError("Judge returned an empty response.")

    fence_match = _JSON_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match else cleaned

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise EvalJudgeError("Judge response did not contain a valid JSON object.") from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise EvalJudgeError(f"Judge returned malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise EvalJudgeError("Judge JSON response must be an object.")
    return parsed


def _format_contexts_block(contexts: Sequence[str]) -> str:
    if not contexts:
        return "(no context chunks retrieved)"
    return "\n\n".join(f"[{idx}] {chunk.strip()}" for idx, chunk in enumerate(contexts, start=1))


def _informative_tokens(text: str) -> list[str]:
    tokens = tokenize(_strip_citations(text))
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered or tokens


def _split_statements(text: str) -> list[str]:
    cleaned = _strip_citations(text)
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts or [cleaned]


def _overall_score(
    faithfulness: JudgeMetricDetail | None,
    answer_relevance: JudgeMetricDetail | None,
    context_recall: JudgeMetricDetail | None,
) -> float | None:
    scores = [
        detail.score
        for detail in (faithfulness, answer_relevance, context_recall)
        if detail is not None
    ]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def _evaluate_verdict_list(
    payload: dict[str, object],
    *,
    list_key: str,
    verdict_key: str,
) -> tuple[float, int | None, int | None]:
    items = payload.get(list_key)
    if isinstance(items, list) and items:
        valid_items = [item for item in items if isinstance(item, dict)]
        if valid_items:
            supported = sum(1 for item in valid_items if bool(item.get(verdict_key)))
            total = len(valid_items)
            return round(supported / total, 4), supported, total
    return _clamp_score(payload.get("score")), None, None


class LLMEvalJudge:
    """LLM-as-a-judge evaluator computing Faithfulness, Answer Relevance, and Context Recall."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        *,
        default_model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self._llm = llm_provider
        self._default_model = (default_model or llm_provider.model_name).strip()
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def provider_name(self) -> str:
        """Identifier for the underlying LLM provider."""
        return self._llm.provider_name

    @property
    def model_name(self) -> str:
        """Default judge model identifier."""
        return self._default_model

    async def _call_json(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
    ) -> tuple[dict[str, object], int, float | None]:
        parts: list[str] = []
        total_tokens = 0
        cost_usd: float | None = None

        try:
            async for chunk in self._llm.stream_chat(
                messages,
                model=model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            ):
                if chunk.delta:
                    parts.append(chunk.delta)
                if chunk.total_tokens is not None:
                    total_tokens = chunk.total_tokens
                if chunk.cost_usd is not None:
                    cost_usd = chunk.cost_usd
        except (LLMError, ValueError) as exc:
            raise EvalJudgeError(f"Judge LLM request failed: {exc}") from exc

        payload = _extract_json_object("".join(parts))
        return payload, total_tokens, cost_usd

    async def _score_faithfulness(
        self,
        *,
        question: str,
        generated_answer: str,
        contexts: Sequence[str],
        model: str,
    ) -> tuple[JudgeMetricDetail, int, float | None]:
        clean_answer = _strip_citations(generated_answer)
        if not clean_answer:
            return (
                JudgeMetricDetail(
                    score=0.0,
                    reason="Generated answer is empty.",
                    supported_claims=0,
                    total_claims=0,
                ),
                0,
                None,
            )

        if not contexts:
            if _is_abstention(clean_answer):
                return (
                    JudgeMetricDetail(
                        score=1.0,
                        reason="Answer abstained cleanly with no retrieved context.",
                        supported_claims=0,
                        total_claims=0,
                    ),
                    0,
                    None,
                )
            return (
                JudgeMetricDetail(
                    score=0.0,
                    reason="Answer makes claims without any retrieved context.",
                    supported_claims=0,
                    total_claims=len(_split_statements(clean_answer)),
                ),
                0,
                None,
            )

        if _is_abstention(clean_answer):
            return (
                JudgeMetricDetail(
                    score=1.0,
                    reason="Answer abstained rather than making unsupported claims.",
                    supported_claims=0,
                    total_claims=0,
                ),
                0,
                None,
            )

        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a strict RAG Faithfulness (groundedness) judge. "
                    "Decompose the candidate answer into atomic factual claims and judge whether "
                    "each claim is directly supported by the retrieved context chunks. "
                    "Return ONLY valid JSON with this exact schema: "
                    '{"claims":[{"claim":"...","supported":true,"reason":"..."}],'
                    '"score":0.0,"reason":"brief summary"}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question.strip()}\n\n"
                    f"Retrieved Contexts:\n{_format_contexts_block(contexts)}\n\n"
                    f"Candidate Answer:\n{generated_answer.strip()}"
                ),
            ),
        ]
        payload, tokens, cost = await self._call_json(messages, model=model)
        score, supported, total = _evaluate_verdict_list(
            payload,
            list_key="claims",
            verdict_key="supported",
        )
        reason = str(payload.get("reason", "")).strip()
        if not reason and supported is not None and total is not None:
            reason = f"{supported}/{total} claims supported by retrieved context."
        return (
            JudgeMetricDetail(
                score=score,
                reason=reason,
                supported_claims=supported,
                total_claims=total,
            ),
            tokens,
            cost,
        )

    async def _score_answer_relevance(
        self,
        *,
        question: str,
        generated_answer: str,
        model: str,
    ) -> tuple[JudgeMetricDetail, int, float | None]:
        clean_answer = _strip_citations(generated_answer)
        if not clean_answer or _is_abstention(clean_answer):
            return (
                JudgeMetricDetail(
                    score=0.0,
                    reason="Answer did not address the question.",
                ),
                0,
                None,
            )

        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a strict RAG Answer Relevance judge. "
                    "Assess how directly, completely, and concisely the candidate answer addresses "
                    "the user question without off-topic filler. "
                    "Return ONLY valid JSON with this exact schema: "
                    '{"score":0.0,"addresses_question":true,"reason":"brief summary"}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question.strip()}\n\n"
                    f"Candidate Answer:\n{generated_answer.strip()}"
                ),
            ),
        ]
        payload, tokens, cost = await self._call_json(messages, model=model)
        raw_score = payload.get("score")
        if raw_score is None and "addresses_question" in payload:
            score = 1.0 if bool(payload["addresses_question"]) else 0.0
        else:
            score = _clamp_score(raw_score)
        reason = str(payload.get("reason", "")).strip()
        return JudgeMetricDetail(score=score, reason=reason), tokens, cost

    async def _score_context_recall(
        self,
        *,
        question: str,
        expected_answer: str,
        contexts: Sequence[str],
        model: str,
    ) -> tuple[JudgeMetricDetail, int, float | None]:
        if not expected_answer.strip():
            return (
                JudgeMetricDetail(
                    score=0.0,
                    reason="Expected answer is empty.",
                    supported_claims=0,
                    total_claims=0,
                ),
                0,
                None,
            )

        if not contexts:
            return (
                JudgeMetricDetail(
                    score=0.0,
                    reason="No context chunks were retrieved to support the expected answer.",
                    supported_claims=0,
                    total_claims=len(_split_statements(expected_answer)),
                ),
                0,
                None,
            )

        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a strict RAG Context Recall judge. "
                    "Break the expected reference answer into key ground-truth facts and verify "
                    "whether each fact can be attributed to the retrieved context chunks. "
                    "Return ONLY valid JSON with this exact schema: "
                    '{"facts":[{"fact":"...","attributed":true,"reason":"..."}],'
                    '"score":0.0,"reason":"brief summary"}.'
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question.strip()}\n\n"
                    f"Expected Reference Answer:\n{expected_answer.strip()}\n\n"
                    f"Retrieved Contexts:\n{_format_contexts_block(contexts)}"
                ),
            ),
        ]
        payload, tokens, cost = await self._call_json(messages, model=model)
        score, supported, total = _evaluate_verdict_list(
            payload,
            list_key="facts",
            verdict_key="attributed",
        )
        reason = str(payload.get("reason", "")).strip()
        if not reason and supported is not None and total is not None:
            reason = f"{supported}/{total} expected facts present in retrieved context."
        return (
            JudgeMetricDetail(
                score=score,
                reason=reason,
                supported_claims=supported,
                total_claims=total,
            ),
            tokens,
            cost,
        )

    async def evaluate_case(
        self,
        *,
        question: str,
        generated_answer: str,
        expected_answer: str,
        contexts: Sequence[str],
        judge_model: str | None = None,
    ) -> EvalCaseJudgeResult:
        """Evaluate Faithfulness, Answer Relevance, and Context Recall concurrently."""
        resolved_model = (judge_model or self._default_model).strip()
        if not resolved_model:
            raise ValueError("judge_model must not be blank.")

        started = time.perf_counter()
        (
            (faithfulness, f_tokens, f_cost),
            (answer_relevance, r_tokens, r_cost),
            (context_recall, c_tokens, c_cost),
        ) = await asyncio.gather(
            self._score_faithfulness(
                question=question,
                generated_answer=generated_answer,
                contexts=contexts,
                model=resolved_model,
            ),
            self._score_answer_relevance(
                question=question,
                generated_answer=generated_answer,
                model=resolved_model,
            ),
            self._score_context_recall(
                question=question,
                expected_answer=expected_answer,
                contexts=contexts,
                model=resolved_model,
            ),
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        total_tokens = f_tokens + r_tokens + c_tokens
        known_costs = [cost for cost in (f_cost, r_cost, c_cost) if cost is not None]
        total_cost = round(sum(known_costs), 6) if known_costs else None

        return EvalCaseJudgeResult(
            judge_provider=self.provider_name,
            judge_model=resolved_model,
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
            overall_score=_overall_score(faithfulness, answer_relevance, context_recall),
            judge_latency_ms=latency_ms,
            judge_tokens=total_tokens,
            judge_cost_usd=total_cost,
        )


class LocalEvalJudge:
    """Deterministic offline judge approximating Faithfulness, Relevance, and Context Recall."""

    def __init__(self, model: str = "local-judge-v1") -> None:
        self._model = model

    @property
    def provider_name(self) -> str:
        """Identifier for the local deterministic judge."""
        return "local"

    @property
    def model_name(self) -> str:
        """Default local judge identifier."""
        return self._model

    @staticmethod
    def _statement_support(
        statement: str,
        *,
        context_tokens: set[str],
        context_numbers: set[str],
        threshold: float,
    ) -> bool:
        stmt_tokens = set(_informative_tokens(statement))
        if not stmt_tokens:
            return False
        stmt_numbers = set(_NUMBER_RE.findall(statement))
        if not stmt_numbers.issubset(context_numbers):
            return False
        overlap = len(stmt_tokens & context_tokens) / len(stmt_tokens)
        return overlap >= threshold

    def _local_faithfulness(
        self,
        *,
        generated_answer: str,
        contexts: Sequence[str],
    ) -> JudgeMetricDetail:
        clean_answer = _strip_citations(generated_answer)
        if not clean_answer:
            return JudgeMetricDetail(
                score=0.0,
                reason="Generated answer is empty.",
                supported_claims=0,
                total_claims=0,
            )

        statements = _split_statements(clean_answer)
        if not contexts:
            if _is_abstention(clean_answer):
                return JudgeMetricDetail(
                    score=1.0,
                    reason="Answer abstained cleanly with no retrieved context.",
                    supported_claims=0,
                    total_claims=0,
                )
            return JudgeMetricDetail(
                score=0.0,
                reason="Answer makes claims without any retrieved context.",
                supported_claims=0,
                total_claims=len(statements),
            )

        if _is_abstention(clean_answer):
            return JudgeMetricDetail(
                score=1.0,
                reason="Answer abstained rather than making unsupported claims.",
                supported_claims=0,
                total_claims=0,
            )

        combined_context = "\n".join(contexts)
        context_tokens = set(_informative_tokens(combined_context))
        context_numbers = set(_NUMBER_RE.findall(combined_context))
        supported = sum(
            1
            for stmt in statements
            if self._statement_support(
                stmt,
                context_tokens=context_tokens,
                context_numbers=context_numbers,
                threshold=0.55,
            )
        )
        total = len(statements)
        score = round(supported / total, 4) if total else 0.0
        return JudgeMetricDetail(
            score=score,
            reason=f"{supported}/{total} claims grounded in retrieved chunks.",
            supported_claims=supported,
            total_claims=total,
        )

    def _local_answer_relevance(
        self,
        *,
        question: str,
        generated_answer: str,
    ) -> JudgeMetricDetail:
        clean_answer = _strip_citations(generated_answer)
        if not clean_answer or _is_abstention(clean_answer):
            return JudgeMetricDetail(
                score=0.0,
                reason="Answer did not address the question.",
            )

        q_tokens = set(_informative_tokens(question))
        a_tokens = set(_informative_tokens(clean_answer))
        if not a_tokens:
            return JudgeMetricDetail(score=0.0, reason="Answer contained no informative terms.")
        if not q_tokens:
            return JudgeMetricDetail(score=1.0, reason="Answer provided substantive content.")

        coverage = len(q_tokens & a_tokens) / len(q_tokens)
        if coverage == 0.0:
            return JudgeMetricDetail(
                score=0.0,
                reason="Answer shared no key concepts with the question.",
            )

        score = round(min(1.0, 0.35 + 0.65 * coverage), 4)
        return JudgeMetricDetail(
            score=score,
            reason=f"Matched {len(q_tokens & a_tokens)}/{len(q_tokens)} question terms.",
        )

    def _local_context_recall(
        self,
        *,
        expected_answer: str,
        contexts: Sequence[str],
    ) -> JudgeMetricDetail:
        statements = _split_statements(expected_answer)
        if not statements:
            return JudgeMetricDetail(
                score=0.0,
                reason="Expected answer is empty.",
                supported_claims=0,
                total_claims=0,
            )
        if not contexts:
            return JudgeMetricDetail(
                score=0.0,
                reason="No context chunks were retrieved to support the expected answer.",
                supported_claims=0,
                total_claims=len(statements),
            )

        combined_context = "\n".join(contexts)
        context_tokens = set(_informative_tokens(combined_context))
        context_numbers = set(_NUMBER_RE.findall(combined_context))
        attributed = sum(
            1
            for stmt in statements
            if self._statement_support(
                stmt,
                context_tokens=context_tokens,
                context_numbers=context_numbers,
                threshold=0.5,
            )
        )
        total = len(statements)
        score = round(attributed / total, 4)
        return JudgeMetricDetail(
            score=score,
            reason=f"{attributed}/{total} expected facts present in retrieved context.",
            supported_claims=attributed,
            total_claims=total,
        )

    async def evaluate_case(
        self,
        *,
        question: str,
        generated_answer: str,
        expected_answer: str,
        contexts: Sequence[str],
        judge_model: str | None = None,
    ) -> EvalCaseJudgeResult:
        """Compute deterministic Faithfulness, Answer Relevance, and Context Recall scores."""
        started = time.perf_counter()
        faithfulness = self._local_faithfulness(
            generated_answer=generated_answer,
            contexts=contexts,
        )
        answer_relevance = self._local_answer_relevance(
            question=question,
            generated_answer=generated_answer,
        )
        context_recall = self._local_context_recall(
            expected_answer=expected_answer,
            contexts=contexts,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        resolved_model = (judge_model or self._model).strip() or self._model
        return EvalCaseJudgeResult(
            judge_provider=self.provider_name,
            judge_model=resolved_model,
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
            overall_score=_overall_score(faithfulness, answer_relevance, context_recall),
            judge_latency_ms=latency_ms,
        )


def build_eval_judge(settings: Settings) -> EvalJudge:
    """Instantiate the configured LLM-as-a-judge backend from application settings."""
    provider = settings.eval_judge_provider.strip().lower()
    judge_model = settings.eval_judge_model.strip() or settings.llm_model

    if provider in {"llm", "openrouter"}:
        if not settings.openrouter_api_key.strip():
            raise ValueError(
                "EVALLENS_OPENROUTER_API_KEY must be set when EVALLENS_EVAL_JUDGE_PROVIDER=llm."
            )
        llm = OpenRouterLLMProvider(
            api_key=settings.openrouter_api_key,
            model=judge_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )
        return LLMEvalJudge(
            llm,
            default_model=judge_model,
            temperature=settings.eval_judge_temperature,
            max_tokens=settings.eval_judge_max_tokens,
        )

    if provider == "auto" and settings.openrouter_api_key.strip():
        llm = OpenRouterLLMProvider(
            api_key=settings.openrouter_api_key,
            model=judge_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )
        return LLMEvalJudge(
            llm,
            default_model=judge_model,
            temperature=settings.eval_judge_temperature,
            max_tokens=settings.eval_judge_max_tokens,
        )

    return LocalEvalJudge()
