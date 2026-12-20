"""User/organization-scoped evaluation run and async execution API endpoints."""

import asyncio
import contextlib
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status

from app.config import Settings, get_settings
from app.models.auth import AuthContext
from app.models.eval_run import (
    BenchmarkReportFormat,
    ComparisonAggregation,
    ComparisonSortBy,
    EvalCaseDiffStatus,
    EvalCaseHistoryResponse,
    EvalCaseResult,
    EvalRunCreateRequest,
    EvalRunDiffResponse,
    EvalRunExecuteRequest,
    EvalRunHistoryResponse,
    EvalRunJudgeRequest,
    EvalRunRecord,
    EvalRunStatus,
    EvalRunTriggerRequest,
    ModelBenchmarkExecuteRequest,
    ModelBenchmarkExecuteResponse,
    ModelComparisonMatrixResponse,
)
from app.routers.eval_datasets import get_eval_dataset_store
from app.routers.search import get_hybrid_search_service
from app.services.auth import require_auth
from app.services.benchmark_report import (
    export_comparison_report,
    export_eval_run_report,
    export_run_diff_report,
)
from app.services.eval_judge import EvalJudge, build_eval_judge
from app.services.eval_runner import (
    EvalDatasetEmptyError,
    EvalDatasetNotFoundError,
    EvalRunConflictError,
    EvalRunnerError,
    EvalRunnerService,
    EvalRunNotFoundError,
)
from app.services.hybrid_search import HybridSearchService
from app.services.llm import LLMProvider, build_llm_provider
from app.services.model_comparison import build_model_comparison_matrix
from app.services.run_diff import build_eval_run_diff
from app.services.store import EvalDatasetStore, EvalRunStore

router = APIRouter(prefix="/api/eval-runs", tags=["eval-runs"])


def get_eval_run_store(request: Request) -> EvalRunStore:
    """Resolve the application-scoped EvalRunStore from FastAPI app state."""
    store = getattr(request.app.state, "eval_run_store", None)
    if not isinstance(store, EvalRunStore):
        store = EvalRunStore()
        request.app.state.eval_run_store = store
    return store


def get_llm_provider(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> LLMProvider:
    """Resolve or lazily initialize the configured LLM provider."""
    provider: LLMProvider | None = getattr(request.app.state, "llm_provider", None)
    if provider is None:
        provider = build_llm_provider(settings)
        request.app.state.llm_provider = provider
    return provider


def get_eval_judge(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> EvalJudge:
    """Resolve or lazily initialize the configured LLM-as-a-judge backend."""
    judge: EvalJudge | None = getattr(request.app.state, "eval_judge", None)
    if judge is None:
        judge = build_eval_judge(settings)
        request.app.state.eval_judge = judge
    return judge


def get_eval_runner_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    run_store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    dataset_store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
    search_service: Annotated[HybridSearchService, Depends(get_hybrid_search_service)],
    llm_provider: Annotated[LLMProvider, Depends(get_llm_provider)],
    eval_judge: Annotated[EvalJudge, Depends(get_eval_judge)],
) -> EvalRunnerService:
    """Resolve or lazily initialize EvalRunnerService synced with current app state."""
    runner = getattr(request.app.state, "eval_runner_service", None)
    if (
        not isinstance(runner, EvalRunnerService)
        or runner.llm_provider is not llm_provider
        or runner.search_service is not search_service
        or runner.eval_judge is not eval_judge
    ):
        runner = EvalRunnerService(
            run_store=run_store,
            dataset_store=dataset_store,
            search_service=search_service,
            llm_provider=llm_provider,
            eval_judge=eval_judge,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_tokens,
            default_max_concurrency=settings.eval_max_concurrency,
        )
        request.app.state.eval_runner_service = runner
    return runner


def _translate_runner_error(exc: EvalRunnerError) -> HTTPException:
    if isinstance(exc, (EvalDatasetNotFoundError, EvalRunNotFoundError)):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, EvalRunConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("", response_model=EvalRunRecord, status_code=status.HTTP_201_CREATED)
async def create_eval_run(
    payload: EvalRunCreateRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
) -> EvalRunRecord:
    """Register a scoped evaluation run, optionally launching execution immediately."""
    if payload.execute:
        assert payload.dataset_id is not None
        try:
            return await runner.start_run(
                dataset_id=payload.dataset_id,
                name=payload.name,
                corpus_id=payload.corpus_id,
                model=payload.model,
                config=payload.config,
                scope_key=auth.scope_key,
                created_by=auth.user_id,
                org_id=auth.org_id,
                wait=payload.wait,
            )
        except EvalRunnerError as exc:
            raise _translate_runner_error(exc) from exc

    return store.create(
        name=payload.name,
        corpus_id=payload.corpus_id,
        dataset_id=payload.dataset_id,
        model=payload.model,
        config=payload.config,
        scope_key=auth.scope_key,
        created_by=auth.user_id,
        org_id=auth.org_id,
    )


@router.post("/execute", response_model=EvalRunRecord, status_code=status.HTTP_202_ACCEPTED)
async def execute_eval_run(
    payload: EvalRunExecuteRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
) -> EvalRunRecord:
    """Create and asynchronously execute a golden dataset against any OpenRouter model."""
    try:
        return await runner.start_run(
            dataset_id=payload.dataset_id,
            name=payload.name,
            corpus_id=payload.corpus_id,
            model=payload.model,
            config=payload.config,
            scope_key=auth.scope_key,
            created_by=auth.user_id,
            org_id=auth.org_id,
            wait=payload.wait,
        )
    except (EvalDatasetNotFoundError, EvalDatasetEmptyError, EvalRunnerError) as exc:
        raise _translate_runner_error(exc) from exc


def _split_csv_params(values: list[str] | None) -> list[str] | None:
    """Expand optional repeated or comma-separated query parameters."""
    if not values:
        return None
    parsed: list[str] = []
    for item in values:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return parsed or None


def _report_response(
    content: str,
    media_type: str,
    filename: str,
    *,
    download: bool,
) -> Response:
    disposition = "attachment" if download else "inline"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
    )


@router.get("/compare", response_model=ModelComparisonMatrixResponse)
def compare_eval_models(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    dataset_id: Annotated[str | None, Query()] = None,
    corpus_id: Annotated[str | None, Query()] = None,
    models: Annotated[list[str] | None, Query()] = None,
    run_ids: Annotated[list[str] | None, Query()] = None,
    aggregation: Annotated[ComparisonAggregation, Query()] = ComparisonAggregation.LATEST,
    sort_by: Annotated[ComparisonSortBy, Query()] = ComparisonSortBy.ACCURACY,
) -> ModelComparisonMatrixResponse:
    """Build a side-by-side OpenRouter model comparison matrix (accuracy vs. p95 vs. cost/1k)."""
    scoped_runs = store.list_runs(
        scope_key=auth.scope_key,
        corpus_id=corpus_id,
        dataset_id=dataset_id,
    )
    return build_model_comparison_matrix(
        scoped_runs,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        models=_split_csv_params(models),
        run_ids=_split_csv_params(run_ids),
        aggregation=aggregation,
        sort_by=sort_by,
    )


@router.get("/compare/report")
def export_model_comparison_report(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    report_format: Annotated[
        BenchmarkReportFormat, Query(alias="format")
    ] = BenchmarkReportFormat.MARKDOWN,
    dataset_id: Annotated[str | None, Query()] = None,
    corpus_id: Annotated[str | None, Query()] = None,
    models: Annotated[list[str] | None, Query()] = None,
    run_ids: Annotated[list[str] | None, Query()] = None,
    aggregation: Annotated[ComparisonAggregation, Query()] = ComparisonAggregation.LATEST,
    sort_by: Annotated[ComparisonSortBy, Query()] = ComparisonSortBy.ACCURACY,
    title: Annotated[str | None, Query(max_length=160)] = None,
    include_cases: Annotated[bool, Query()] = False,
    download: Annotated[bool, Query()] = False,
) -> Response:
    """Export the OpenRouter model comparison benchmark report as Markdown or JSON."""
    scoped_runs = store.list_runs(
        scope_key=auth.scope_key,
        corpus_id=corpus_id,
        dataset_id=dataset_id,
    )
    content, media_type, filename = export_comparison_report(
        scoped_runs,
        fmt=report_format,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        models=_split_csv_params(models),
        run_ids=_split_csv_params(run_ids),
        aggregation=aggregation,
        sort_by=sort_by,
        title=title,
        include_cases=include_cases,
    )
    return _report_response(content, media_type, filename, download=download)


@router.post(
    "/compare/execute",
    response_model=ModelBenchmarkExecuteResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def execute_model_comparison_benchmark(
    payload: ModelBenchmarkExecuteRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> ModelBenchmarkExecuteResponse:
    """Launch parallel evaluation runs across multiple OpenRouter models for comparison."""
    try:
        coros = [
            runner.start_run(
                dataset_id=payload.dataset_id,
                name=(
                    f"{payload.name_prefix} · {model_name}"
                    if payload.name_prefix
                    else None
                ),
                corpus_id=payload.corpus_id,
                model=model_name,
                config=payload.config,
                scope_key=auth.scope_key,
                created_by=auth.user_id,
                org_id=auth.org_id,
                wait=payload.wait,
            )
            for model_name in payload.models
        ]
        runs = list(await asyncio.gather(*coros))
    except (EvalDatasetNotFoundError, EvalDatasetEmptyError, EvalRunnerError) as exc:
        raise _translate_runner_error(exc) from exc

    comparison: ModelComparisonMatrixResponse | None = None
    if payload.wait:
        scoped_runs = store.list_runs(
            scope_key=auth.scope_key,
            dataset_id=payload.dataset_id,
            corpus_id=payload.corpus_id,
        )
        comparison = build_model_comparison_matrix(
            scoped_runs,
            dataset_id=payload.dataset_id,
            corpus_id=payload.corpus_id,
            models=payload.models,
            run_ids=[r.id for r in runs],
        )

    return ModelBenchmarkExecuteResponse(
        dataset_id=payload.dataset_id,
        models=payload.models,
        runs=runs,
        comparison=comparison,
    )


@router.post(
    "/{run_id}/execute",
    response_model=EvalRunRecord,
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_eval_run_execution(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
    payload: Annotated[EvalRunTriggerRequest | None, Body()] = None,
) -> EvalRunRecord:
    """Trigger async execution for an existing scoped evaluation run."""
    opts = payload or EvalRunTriggerRequest()
    try:
        return await runner.trigger_existing_run(
            run_id,
            scope_key=auth.scope_key,
            model=opts.model,
            config=opts.config,
            wait=opts.wait,
        )
    except EvalRunnerError as exc:
        raise _translate_runner_error(exc) from exc


@router.post("/{run_id}/cancel", response_model=EvalRunRecord)
async def cancel_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
) -> EvalRunRecord:
    """Cancel an active queued or running evaluation run within scope."""
    try:
        return await runner.cancel_run(run_id, scope_key=auth.scope_key)
    except EvalRunnerError as exc:
        raise _translate_runner_error(exc) from exc


@router.post("/{run_id}/judge", response_model=EvalRunRecord)
async def judge_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
    payload: Annotated[EvalRunJudgeRequest | None, Body()] = None,
) -> EvalRunRecord:
    """Run or re-run LLM-as-a-judge scoring on an existing completed eval run."""
    opts = payload or EvalRunJudgeRequest()
    try:
        return await runner.judge_existing_run(
            run_id,
            scope_key=auth.scope_key,
            judge_model=opts.judge_model,
        )
    except EvalRunnerError as exc:
        raise _translate_runner_error(exc) from exc


@router.get("", response_model=list[EvalRunRecord])
def list_eval_runs(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    corpus_id: Annotated[str | None, Query()] = None,
    dataset_id: Annotated[str | None, Query()] = None,
    model: Annotated[str | None, Query()] = None,
    run_status: Annotated[EvalRunStatus | None, Query(alias="status")] = None,
    limit: Annotated[int | None, Query(ge=1, le=500)] = None,
) -> list[EvalRunRecord]:
    """List persisted evaluation runs within the active user/org scope."""
    return store.list_runs(
        scope_key=auth.scope_key,
        corpus_id=corpus_id,
        dataset_id=dataset_id,
        model=model,
        status=run_status,
        limit=limit,
    )


@router.get("/history", response_model=EvalRunHistoryResponse)
def get_eval_run_history(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    dataset_id: Annotated[str | None, Query()] = None,
    corpus_id: Annotated[str | None, Query()] = None,
    model: Annotated[str | None, Query()] = None,
    run_status: Annotated[EvalRunStatus | None, Query(alias="status")] = None,
    include_incomplete: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> EvalRunHistoryResponse:
    """Return chronological evaluation run history and metric regression deltas."""
    return store.get_run_history(
        scope_key=auth.scope_key,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        model=model,
        status=run_status,
        include_incomplete=include_incomplete,
        limit=limit,
    )


@router.get("/cases/{case_id}/history", response_model=EvalCaseHistoryResponse)
def get_eval_case_history(
    case_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    dataset_id: Annotated[str | None, Query()] = None,
    corpus_id: Annotated[str | None, Query()] = None,
    model: Annotated[str | None, Query()] = None,
    metric: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> EvalCaseHistoryResponse:
    """Return chronological per-question scores and deltas across persisted runs."""
    return store.get_case_history(
        case_id,
        scope_key=auth.scope_key,
        dataset_id=dataset_id,
        corpus_id=corpus_id,
        model=model,
        metric=metric,
        limit=limit,
    )


@router.get("/diff", response_model=EvalRunDiffResponse)
def diff_eval_runs(
    base_run_id: Annotated[str, Query(min_length=1)],
    target_run_id: Annotated[str, Query(min_length=1)],
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    primary_metric: Annotated[str | None, Query()] = None,
    change_filter: Annotated[EvalCaseDiffStatus | None, Query()] = None,
) -> EvalRunDiffResponse:
    """Compare two scoped eval runs case-by-case for improvements and regressions."""
    base_run = store.get(base_run_id.strip(), scope_key=auth.scope_key)
    if base_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Base eval run '{base_run_id}' not found.",
        )
    target_run = store.get(target_run_id.strip(), scope_key=auth.scope_key)
    if target_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target eval run '{target_run_id}' not found.",
        )
    return build_eval_run_diff(
        base_run,
        target_run,
        primary_metric=primary_metric,
        change_filter=change_filter,
    )


@router.get("/diff/report")
def export_eval_run_diff_report(
    base_run_id: Annotated[str, Query(min_length=1)],
    target_run_id: Annotated[str, Query(min_length=1)],
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    report_format: Annotated[
        BenchmarkReportFormat, Query(alias="format")
    ] = BenchmarkReportFormat.MARKDOWN,
    primary_metric: Annotated[str | None, Query()] = None,
    change_filter: Annotated[EvalCaseDiffStatus | None, Query()] = None,
    title: Annotated[str | None, Query(max_length=160)] = None,
    download: Annotated[bool, Query()] = False,
) -> Response:
    """Export a run-to-run regression diff report as Markdown or JSON."""
    base_run = store.get(base_run_id.strip(), scope_key=auth.scope_key)
    if base_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Base eval run '{base_run_id}' not found.",
        )
    target_run = store.get(target_run_id.strip(), scope_key=auth.scope_key)
    if target_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target eval run '{target_run_id}' not found.",
        )
    content, media_type, filename = export_run_diff_report(
        base_run,
        target_run,
        fmt=report_format,
        primary_metric=primary_metric,
        change_filter=change_filter,
        title=title,
    )
    return _report_response(content, media_type, filename, download=download)


@router.get("/{run_id}", response_model=EvalRunRecord)
def get_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> EvalRunRecord:
    """Fetch a single evaluation run within the active user/org scope."""
    record = store.get(run_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    return record


@router.get("/{run_id}/results", response_model=list[EvalCaseResult])
def get_eval_run_results(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> list[EvalCaseResult]:
    """Fetch per-question execution results for a scoped evaluation run."""
    record = store.get(run_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    return record.case_results


@router.get("/{run_id}/report")
def export_single_eval_run_report(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    report_format: Annotated[
        BenchmarkReportFormat, Query(alias="format")
    ] = BenchmarkReportFormat.MARKDOWN,
    include_cases: Annotated[bool, Query()] = True,
    title: Annotated[str | None, Query(max_length=160)] = None,
    download: Annotated[bool, Query()] = False,
) -> Response:
    """Export a single scoped evaluation run benchmark report as Markdown or JSON."""
    record = store.get(run_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    content, media_type, filename = export_eval_run_report(
        record,
        fmt=report_format,
        title=title,
        include_cases=include_cases,
    )
    return _report_response(content, media_type, filename, download=download)


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    runner: Annotated[EvalRunnerService, Depends(get_eval_runner_service)],
) -> Response:
    """Cancel if running and delete an evaluation run within the active user/org scope."""
    existing = store.get(run_id, scope_key=auth.scope_key)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    if existing.status in {EvalRunStatus.QUEUED, EvalRunStatus.RUNNING}:
        with contextlib.suppress(EvalRunnerError):
            await runner.cancel_run(run_id, scope_key=auth.scope_key)

    if not store.delete(run_id, scope_key=auth.scope_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
