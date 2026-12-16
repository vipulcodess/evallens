"""Async evaluation runner executing golden datasets against OpenRouter or local LLMs."""

import asyncio
import contextlib
import math
import time
from collections.abc import Sequence

from app.models.eval_dataset import EvalDatasetRecord, GoldenEvalCase
from app.models.eval_run import (
    EvalCaseJudgeResult,
    EvalCaseResult,
    EvalCaseRetrievalResult,
    EvalCaseStatus,
    EvalRetrievedChunk,
    EvalRunConfig,
    EvalRunRecord,
    EvalRunStatus,
)
from app.models.query import CitationSource
from app.services.citations import build_citation_prompt, extract_citations
from app.services.embeddings import EmbeddingError
from app.services.eval_judge import EvalJudge, EvalJudgeError
from app.services.hybrid_search import HybridSearchService
from app.services.llm import LLMError, LLMProvider
from app.services.query import build_citation_sources as _build_sources
from app.services.reranker import RerankError
from app.services.retrieval_metrics import evaluate_case_retrieval
from app.services.store import EvalDatasetStore, EvalRunStore

_EMPTY_CORPUS_ANSWER = (
    "I could not find any relevant chunks in the indexed corpus to answer this question."
)


class EvalRunnerError(Exception):
    """Base error for evaluation runner validation and lifecycle issues."""


class EvalDatasetNotFoundError(EvalRunnerError):
    """Raised when the referenced golden evaluation dataset does not exist in scope."""


class EvalDatasetEmptyError(EvalRunnerError):
    """Raised when attempting to execute an evaluation dataset with zero cases."""


class EvalRunNotFoundError(EvalRunnerError):
    """Raised when the referenced evaluation run does not exist in scope."""


class EvalRunConflictError(EvalRunnerError):
    """Raised when a run state transition is invalid (e.g. already running)."""


def _percentile(values: Sequence[float], quantile: float) -> float:
    """Compute linear-interpolated percentile in [0, 1] over numeric values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = quantile * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    fraction = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _mean(values: Sequence[float]) -> float:
    """Return arithmetic mean of values, or 0.0 when empty."""
    return (sum(values) / len(values)) if values else 0.0


def compute_run_metrics(results: Sequence[EvalCaseResult]) -> dict[str, float]:
    """Aggregate execution latency, token usage, cost, and citation coverage metrics."""
    total_cases = len(results)
    if total_cases == 0:
        return {}

    completed = [res for res in results if res.status == EvalCaseStatus.COMPLETED]
    failed = [res for res in results if res.status == EvalCaseStatus.FAILED]

    latencies = [res.latency_ms for res in completed]
    retrieval_latencies = [res.retrieval_latency_ms for res in completed]
    generation_latencies = [res.generation_latency_ms for res in completed]
    ttfts = [res.ttft_ms for res in completed if res.ttft_ms is not None]

    total_prompt_tokens = sum(res.prompt_tokens for res in completed)
    total_completion_tokens = sum(res.completion_tokens for res in completed)
    total_tokens = sum(res.total_tokens for res in completed)

    completed_count = len(completed)
    cited_cases = sum(1 for res in completed if len(res.cited_indices) > 0)
    invalid_cited_cases = sum(1 for res in completed if len(res.invalid_indices) > 0)

    metrics: dict[str, float] = {
        "total_cases": float(total_cases),
        "completed_cases": float(completed_count),
        "failed_cases": float(len(failed)),
        "completion_rate": round(completed_count / total_cases, 4),
        "avg_latency_ms": round(_mean(latencies), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        "avg_retrieval_latency_ms": round(_mean(retrieval_latencies), 2),
        "avg_generation_latency_ms": round(_mean(generation_latencies), 2),
        "total_prompt_tokens": float(total_prompt_tokens),
        "total_completion_tokens": float(total_completion_tokens),
        "total_tokens": float(total_tokens),
        "avg_tokens_per_case": round(total_tokens / completed_count, 2) if completed_count else 0.0,
        "citation_coverage_rate": (
            round(cited_cases / completed_count, 4) if completed_count else 0.0
        ),
        "invalid_citation_rate": (
            round(invalid_cited_cases / completed_count, 4) if completed_count else 0.0
        ),
    }
    if ttfts:
        metrics["avg_ttft_ms"] = round(_mean(ttfts), 2)

    known_costs = [res.cost_usd for res in completed if res.cost_usd is not None]
    if known_costs:
        metrics["total_cost_usd"] = round(sum(known_costs), 6)

    effective_scores: list[dict[str, float]] = []
    for res in completed:
        case_scores = dict(res.scores)
        if res.expected_source_chunk_ids and "mrr" not in case_scores:
            fallback_scores, _ = evaluate_case_retrieval(
                res.expected_source_chunk_ids,
                res.retrieved_chunk_ids,
                top_k=max(1, len(res.retrieved_chunk_ids)),
            )
            case_scores = {**fallback_scores, **case_scores}
        effective_scores.append(case_scores)

    for score_key, metric_key in (
        ("mrr", "mrr"),
        ("recall_at_k", "recall_at_k"),
        ("recall_at_1", "recall_at_1"),
        ("recall_at_3", "recall_at_3"),
        ("recall_at_5", "recall_at_5"),
        ("recall_at_10", "recall_at_10"),
        ("hit_at_k", "hit_at_k"),
        ("faithfulness", "avg_faithfulness"),
        ("answer_relevance", "avg_answer_relevance"),
        ("context_recall", "avg_context_recall"),
        ("judge_overall", "avg_judge_score"),
    ):
        vals = [eff[score_key] for eff in effective_scores if score_key in eff]
        if vals:
            metrics[metric_key] = round(_mean(vals), 4)

    retrieval_eval_count = sum(1 for eff in effective_scores if "mrr" in eff)
    if retrieval_eval_count > 0:
        metrics["retrieval_eval_cases"] = float(retrieval_eval_count)

    judge_tokens = [res.judge.judge_tokens for res in completed if res.judge is not None]
    if any(tokens > 0 for tokens in judge_tokens):
        metrics["total_judge_tokens"] = float(sum(judge_tokens))

    judge_costs = [
        res.judge.judge_cost_usd
        for res in completed
        if res.judge is not None and res.judge.judge_cost_usd is not None
    ]
    if judge_costs:
        metrics["total_judge_cost_usd"] = round(sum(judge_costs), 6)

    return metrics


def _apply_judge_scores(
    base_scores: dict[str, float],
    judge_result: EvalCaseJudgeResult,
) -> dict[str, float]:
    """Return a copy of scores populated with LLM-as-a-judge metrics."""
    next_scores = dict(base_scores)
    if judge_result.faithfulness is not None:
        next_scores["faithfulness"] = judge_result.faithfulness.score
    if judge_result.answer_relevance is not None:
        next_scores["answer_relevance"] = judge_result.answer_relevance.score
    if judge_result.context_recall is not None:
        next_scores["context_recall"] = judge_result.context_recall.score
    if judge_result.overall_score is not None:
        next_scores["judge_overall"] = judge_result.overall_score
    return next_scores


def _to_retrieved_snapshots(sources: Sequence[CitationSource]) -> list[EvalRetrievedChunk]:
    """Convert CitationSource list into compact EvalRetrievedChunk snapshots."""
    return [
        EvalRetrievedChunk(
            citation_index=src.citation_index,
            chunk_id=src.chunk_id,
            document_id=src.document_id,
            filename=src.filename,
            content=src.content,
            rrf_score=src.rrf_score,
            rerank_score=src.rerank_score,
        )
        for src in sources
    ]


class EvalRunnerService:
    """Async coordinator executing golden evaluation datasets against RAG + OpenRouter models."""

    def __init__(
        self,
        *,
        run_store: EvalRunStore,
        dataset_store: EvalDatasetStore,
        search_service: HybridSearchService,
        llm_provider: LLMProvider,
        eval_judge: EvalJudge | None = None,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1024,
        default_max_concurrency: int = 4,
    ) -> None:
        self._run_store = run_store
        self._dataset_store = dataset_store
        self._search_service = search_service
        self._llm = llm_provider
        self._eval_judge = eval_judge
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._default_max_concurrency = default_max_concurrency
        self._tasks: dict[str, asyncio.Task[EvalRunRecord]] = {}

    @property
    def llm_provider(self) -> LLMProvider:
        """Return the active LLM provider used by this runner."""
        return self._llm

    @property
    def eval_judge(self) -> EvalJudge | None:
        """Return the active LLM-as-a-judge evaluator, if configured."""
        return self._eval_judge

    @property
    def search_service(self) -> HybridSearchService:
        """Return the active hybrid search service used by this runner."""
        return self._search_service

    def _resolve_dataset(self, dataset_id: str, *, scope_key: str) -> EvalDatasetRecord:
        dataset = self._dataset_store.get(dataset_id, scope_key=scope_key)
        if dataset is None:
            raise EvalDatasetNotFoundError(f"Eval dataset '{dataset_id}' not found.")
        if not dataset.cases:
            raise EvalDatasetEmptyError(
                f"Eval dataset '{dataset_id}' has no test cases to execute."
            )
        return dataset

    async def start_run(
        self,
        *,
        dataset_id: str,
        model: str,
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
        name: str | None = None,
        corpus_id: str | None = None,
        config: EvalRunConfig | None = None,
        wait: bool = False,
    ) -> EvalRunRecord:
        """Validate dataset, register an EvalRunRecord, and launch async execution."""
        dataset = self._resolve_dataset(dataset_id, scope_key=scope_key)
        resolved_corpus_id = corpus_id or dataset.corpus_id
        resolved_name = name or f"{dataset.name} · {model}"
        resolved_config = config or EvalRunConfig(max_concurrency=self._default_max_concurrency)

        run = self._run_store.create(
            name=resolved_name,
            corpus_id=resolved_corpus_id,
            dataset_id=dataset.id,
            model=model,
            provider=self._llm.provider_name,
            scope_key=scope_key,
            created_by=created_by,
            org_id=org_id,
            config=resolved_config,
            total_cases=len(dataset.cases),
        )
        return await self._schedule_execution(
            run,
            dataset=dataset,
            model=model,
            config=resolved_config,
            wait=wait,
        )

    async def trigger_existing_run(
        self,
        run_id: str,
        *,
        scope_key: str,
        model: str | None = None,
        config: EvalRunConfig | None = None,
        wait: bool = False,
    ) -> EvalRunRecord:
        """Execute an existing registered EvalRunRecord against its configured dataset."""
        run = self._run_store.get(run_id, scope_key=scope_key)
        if run is None:
            raise EvalRunNotFoundError(f"Eval run '{run_id}' not found.")

        if run.status == EvalRunStatus.RUNNING or run.id in self._tasks:
            raise EvalRunConflictError(f"Eval run '{run_id}' is already running.")

        if not run.dataset_id:
            raise EvalRunnerError(f"Eval run '{run_id}' does not reference a dataset_id.")

        dataset = self._resolve_dataset(run.dataset_id, scope_key=scope_key)
        resolved_model = model or run.model
        resolved_config = config or run.config

        return await self._schedule_execution(
            run,
            dataset=dataset,
            model=resolved_model,
            config=resolved_config,
            wait=wait,
        )

    async def cancel_run(self, run_id: str, *, scope_key: str) -> EvalRunRecord:
        """Cancel an active queued or running evaluation task."""
        run = self._run_store.get(run_id, scope_key=scope_key)
        if run is None:
            raise EvalRunNotFoundError(f"Eval run '{run_id}' not found.")

        task = self._tasks.get(run_id)
        if task is None and run.status not in {EvalRunStatus.QUEUED, EvalRunStatus.RUNNING}:
            raise EvalRunConflictError(
                f"Eval run '{run_id}' cannot be cancelled from status '{run.status}'."
            )

        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        updated = self._run_store.update_status(
            run_id,
            scope_key=scope_key,
            status=EvalRunStatus.CANCELLED,
            error="Cancelled by user.",
        )
        assert updated is not None
        return updated

    async def wait_for_run(
        self,
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> EvalRunRecord | None:
        """Await completion of an in-flight run task if active, returning latest run record."""
        task = self._tasks.get(run_id)
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return self._run_store.get(run_id)

    async def judge_existing_run(
        self,
        run_id: str,
        *,
        scope_key: str,
        judge_model: str | None = None,
    ) -> EvalRunRecord:
        """Score or re-score completed cases of an existing eval run with the LLM judge."""
        run = self._run_store.get(run_id, scope_key=scope_key)
        if run is None:
            raise EvalRunNotFoundError(f"Eval run '{run_id}' not found.")
        if run.status in {EvalRunStatus.QUEUED, EvalRunStatus.RUNNING} or run.id in self._tasks:
            raise EvalRunConflictError(
                f"Eval run '{run_id}' cannot be judged while status is '{run.status}'."
            )
        if self._eval_judge is None:
            raise EvalRunnerError("No eval judge is configured.")

        resolved_judge_model = judge_model or run.config.judge_model
        semaphore = asyncio.Semaphore(run.config.max_concurrency)

        async def _score_case(case_result: EvalCaseResult) -> EvalCaseResult:
            if case_result.status != EvalCaseStatus.COMPLETED:
                return case_result
            retrieval_detail = case_result.retrieval
            base_scores = dict(case_result.scores)
            if retrieval_detail is None and case_result.expected_source_chunk_ids:
                retrieval_scores, retrieval_detail = evaluate_case_retrieval(
                    case_result.expected_source_chunk_ids,
                    case_result.retrieved_chunk_ids,
                    top_k=run.config.top_k,
                )
                base_scores = {**retrieval_scores, **base_scores}
            async with semaphore:
                scores, judge_detail = await self._run_judge(
                    question=case_result.question,
                    generated_answer=case_result.generated_answer,
                    expected_answer=case_result.expected_answer,
                    contexts=[chunk.content for chunk in case_result.retrieved_chunks],
                    base_scores=base_scores,
                    judge_model=resolved_judge_model,
                )
            return case_result.model_copy(
                update={"scores": scores, "retrieval": retrieval_detail, "judge": judge_detail}
            )

        updated_cases = list(
            await asyncio.gather(*[_score_case(item) for item in run.case_results])
        )
        updated_metrics = compute_run_metrics(updated_cases)
        updated_run = self._run_store.update_scores(
            run_id,
            scope_key=scope_key,
            case_results=updated_cases,
            metrics=updated_metrics,
        )
        assert updated_run is not None
        return updated_run

    async def _run_judge(
        self,
        *,
        question: str,
        generated_answer: str,
        expected_answer: str,
        contexts: Sequence[str],
        base_scores: dict[str, float],
        judge_model: str | None,
    ) -> tuple[dict[str, float], EvalCaseJudgeResult | None]:
        if self._eval_judge is None:
            return dict(base_scores), None

        resolved_model = (judge_model or self._eval_judge.model_name).strip()
        try:
            judge_result = await self._eval_judge.evaluate_case(
                question=question,
                generated_answer=generated_answer,
                expected_answer=expected_answer,
                contexts=contexts,
                judge_model=resolved_model,
            )
        except (EvalJudgeError, ValueError) as exc:
            return dict(base_scores), EvalCaseJudgeResult(
                judge_provider=self._eval_judge.provider_name,
                judge_model=resolved_model or self._eval_judge.model_name,
                error=str(exc),
            )
        return _apply_judge_scores(base_scores, judge_result), judge_result

    async def shutdown(self) -> None:
        """Cancel and await all active background evaluation tasks during app shutdown."""
        pending = [task for task in self._tasks.values() if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()

    async def _schedule_execution(
        self,
        run: EvalRunRecord,
        *,
        dataset: EvalDatasetRecord,
        model: str,
        config: EvalRunConfig,
        wait: bool,
    ) -> EvalRunRecord:
        task = asyncio.create_task(
            self._execute_run(
                run_id=run.id,
                dataset=dataset,
                corpus_id=run.corpus_id,
                scope_key=run.scope_key,
                model=model,
                config=config,
            ),
            name=f"evallens-run-{run.id}",
        )
        def _cleanup_task(_finished: asyncio.Task[EvalRunRecord]) -> None:
            self._tasks.pop(run.id, None)

        self._tasks[run.id] = task
        task.add_done_callback(_cleanup_task)

        if wait:
            return await task
        return run

    async def _execute_run(
        self,
        *,
        run_id: str,
        dataset: EvalDatasetRecord,
        corpus_id: str,
        scope_key: str,
        model: str,
        config: EvalRunConfig,
    ) -> EvalRunRecord:
        self._run_store.mark_running(
            run_id,
            total_cases=len(dataset.cases),
            scope_key=scope_key,
            provider=self._llm.provider_name,
            model=model,
            config=config,
        )

        semaphore = asyncio.Semaphore(config.max_concurrency)
        try:
            case_results = await asyncio.gather(
                *[
                    self._evaluate_case(
                        run_id=run_id,
                        case=case,
                        corpus_id=corpus_id,
                        scope_key=scope_key,
                        model=model,
                        config=config,
                        semaphore=semaphore,
                    )
                    for case in dataset.cases
                ]
            )
        except asyncio.CancelledError:
            self._run_store.update_status(
                run_id,
                scope_key=scope_key,
                status=EvalRunStatus.CANCELLED,
                error="Cancelled during execution.",
            )
            raise
        except Exception as exc:
            self._run_store.finalize_run(
                run_id,
                status=EvalRunStatus.FAILED,
                metrics={},
                error=f"Unexpected eval runner error: {exc}",
            )
            raise

        metrics = compute_run_metrics(case_results)
        failed_results = [res for res in case_results if res.status == EvalCaseStatus.FAILED]
        all_failed = len(failed_results) == len(case_results) and len(case_results) > 0
        final_status = EvalRunStatus.FAILED if all_failed else EvalRunStatus.COMPLETED
        run_error = failed_results[0].error if all_failed else None

        finalized = self._run_store.finalize_run(
            run_id,
            status=final_status,
            metrics=metrics,
            case_results=list(case_results),
            error=run_error,
        )
        assert finalized is not None
        return finalized

    async def _evaluate_case(
        self,
        *,
        run_id: str,
        case: GoldenEvalCase,
        corpus_id: str,
        scope_key: str,
        model: str,
        config: EvalRunConfig,
        semaphore: asyncio.Semaphore,
    ) -> EvalCaseResult:
        async with semaphore:
            case_started = time.perf_counter()
            retrieval_ms = 0.0
            generation_ms = 0.0
            ttft_ms: float | None = None
            sources: list[CitationSource] = []
            retrieval_completed = False
            retrieval_scores: dict[str, float] = {}
            retrieval_detail: EvalCaseRetrievalResult | None = None

            try:
                retrieval_started = time.perf_counter()
                search_response = await self._search_service.search(
                    case.question,
                    scope_key=scope_key,
                    corpus_id=corpus_id,
                    top_k=config.top_k,
                    candidate_k=config.candidate_k,
                    rrf_k=config.rrf_k,
                    dense_weight=config.dense_weight,
                    bm25_weight=config.bm25_weight,
                    rerank=config.rerank,
                    rerank_top_n=config.rerank_top_n,
                )
                retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000.0, 2)
                retrieval_completed = True
                sources = _build_sources(search_response)
                retrieved_chunk_ids = [src.chunk_id for src in sources]
                retrieval_scores, retrieval_detail = evaluate_case_retrieval(
                    case.expected_source_chunk_ids,
                    retrieved_chunk_ids,
                    top_k=config.top_k,
                )

                if not sources:
                    total_ms = round((time.perf_counter() - case_started) * 1000.0, 2)
                    scores = dict(retrieval_scores)
                    judge_detail: EvalCaseJudgeResult | None = None
                    if config.judge_enabled:
                        scores, judge_detail = await self._run_judge(
                            question=case.question,
                            generated_answer=_EMPTY_CORPUS_ANSWER,
                            expected_answer=case.expected_answer,
                            contexts=[],
                            base_scores=retrieval_scores,
                            judge_model=config.judge_model,
                        )
                    result = EvalCaseResult(
                        case_id=case.id,
                        question=case.question,
                        expected_answer=case.expected_answer,
                        expected_source_chunk_ids=list(case.expected_source_chunk_ids),
                        generated_answer=_EMPTY_CORPUS_ANSWER,
                        status=EvalCaseStatus.COMPLETED,
                        latency_ms=total_ms,
                        retrieval_latency_ms=retrieval_ms,
                        generation_latency_ms=0.0,
                        scores=scores,
                        retrieval=retrieval_detail,
                        judge=judge_detail,
                    )
                    self._run_store.record_case_result(run_id, result)
                    return result

                messages = build_citation_prompt(case.question, sources)
                temperature = (
                    config.temperature
                    if config.temperature is not None
                    else self._default_temperature
                )
                max_tokens = (
                    config.max_tokens if config.max_tokens is not None else self._default_max_tokens
                )

                gen_started = time.perf_counter()
                answer_parts: list[str] = []
                prompt_tokens = 0
                completion_tokens = 0
                total_tokens = 0
                cost_usd: float | None = None

                async for chunk in self._llm.stream_chat(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    if chunk.delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - gen_started) * 1000.0, 2)
                        answer_parts.append(chunk.delta)
                    if chunk.prompt_tokens is not None:
                        prompt_tokens = chunk.prompt_tokens
                    if chunk.completion_tokens is not None:
                        completion_tokens = chunk.completion_tokens
                    if chunk.total_tokens is not None:
                        total_tokens = chunk.total_tokens
                    if chunk.cost_usd is not None:
                        cost_usd = chunk.cost_usd

                generation_ms = round((time.perf_counter() - gen_started) * 1000.0, 2)
                full_answer = "".join(answer_parts)
                spans, cited_indices, invalid_indices = extract_citations(full_answer, sources)

                source_by_idx = {src.citation_index: src for src in sources}
                cited_chunk_ids: list[str] = []
                for idx in cited_indices:
                    src = source_by_idx.get(idx)
                    if src is not None and src.chunk_id not in cited_chunk_ids:
                        cited_chunk_ids.append(src.chunk_id)

                scores = dict(retrieval_scores)
                judge_detail = None
                if config.judge_enabled:
                    scores, judge_detail = await self._run_judge(
                        question=case.question,
                        generated_answer=full_answer,
                        expected_answer=case.expected_answer,
                        contexts=[src.content for src in sources],
                        base_scores=retrieval_scores,
                        judge_model=config.judge_model,
                    )

                total_ms = round((time.perf_counter() - case_started) * 1000.0, 2)
                result = EvalCaseResult(
                    case_id=case.id,
                    question=case.question,
                    expected_answer=case.expected_answer,
                    expected_source_chunk_ids=list(case.expected_source_chunk_ids),
                    generated_answer=full_answer,
                    status=EvalCaseStatus.COMPLETED,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    retrieved_chunks=_to_retrieved_snapshots(sources),
                    citations=spans,
                    cited_indices=cited_indices,
                    invalid_indices=invalid_indices,
                    cited_chunk_ids=cited_chunk_ids,
                    latency_ms=total_ms,
                    retrieval_latency_ms=retrieval_ms,
                    generation_latency_ms=generation_ms,
                    ttft_ms=ttft_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    cost_usd=cost_usd,
                    scores=scores,
                    retrieval=retrieval_detail,
                    judge=judge_detail,
                )
            except (LLMError, EmbeddingError, RerankError, ValueError) as exc:
                total_ms = round((time.perf_counter() - case_started) * 1000.0, 2)
                result = EvalCaseResult(
                    case_id=case.id,
                    question=case.question,
                    expected_answer=case.expected_answer,
                    expected_source_chunk_ids=list(case.expected_source_chunk_ids),
                    status=EvalCaseStatus.FAILED,
                    error=str(exc),
                    retrieved_chunk_ids=[src.chunk_id for src in sources],
                    retrieved_chunks=_to_retrieved_snapshots(sources),
                    latency_ms=total_ms,
                    retrieval_latency_ms=retrieval_ms,
                    generation_latency_ms=generation_ms,
                    scores=dict(retrieval_scores) if retrieval_completed else {},
                    retrieval=retrieval_detail if retrieval_completed else None,
                )

            self._run_store.record_case_result(run_id, result)
            return result
