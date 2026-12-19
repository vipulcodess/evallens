"""SQLite-backed repository for eval runs, per-question scores, and regression tracking."""

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from app.models.eval_run import (
    EvalCaseHistoryEntry,
    EvalCaseHistoryResponse,
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunHistoryPoint,
    EvalRunHistoryResponse,
    EvalRunRecord,
    EvalRunStatus,
)

_DELTA_EPSILON = 1e-6

_LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "avg_latency_ms",
        "p95_latency_ms",
        "avg_retrieval_latency_ms",
        "avg_generation_latency_ms",
        "avg_ttft_ms",
        "total_cost_usd",
        "total_judge_cost_usd",
        "total_tokens",
        "avg_tokens_per_case",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_judge_tokens",
        "invalid_citation_rate",
        "failed_cases",
    }
)

_NEUTRAL_METRICS: frozenset[str] = frozenset(
    {
        "total_cases",
        "retrieval_eval_cases",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    created_by TEXT NOT NULL,
    org_id TEXT,
    name TEXT NOT NULL,
    corpus_id TEXT NOT NULL,
    dataset_id TEXT,
    model TEXT NOT NULL,
    provider TEXT,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    total_cases INTEGER NOT NULL DEFAULT 0,
    completed_cases INTEGER NOT NULL DEFAULT 0,
    failed_cases INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_scope_created
    ON eval_runs (scope_key, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_eval_runs_scope_dataset_created
    ON eval_runs (scope_key, dataset_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_eval_runs_scope_model_created
    ON eval_runs (scope_key, model, created_at DESC);

CREATE TABLE IF NOT EXISTS eval_case_results (
    run_id TEXT NOT NULL,
    case_index INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    dataset_id TEXT,
    corpus_id TEXT NOT NULL,
    model TEXT NOT NULL,
    question TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    generated_answer TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    error TEXT,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    retrieval_latency_ms REAL NOT NULL DEFAULT 0.0,
    generation_latency_ms REAL NOT NULL DEFAULT 0.0,
    ttft_ms REAL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    scores_json TEXT NOT NULL DEFAULT '{}',
    payload_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id),
    FOREIGN KEY (run_id) REFERENCES eval_runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_eval_case_results_run_order
    ON eval_case_results (run_id, case_index ASC);

CREATE INDEX IF NOT EXISTS idx_eval_case_results_scope_case_time
    ON eval_case_results (scope_key, case_id, recorded_at ASC);

CREATE TABLE IF NOT EXISTS eval_case_scores (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    dataset_id TEXT,
    corpus_id TEXT NOT NULL,
    model TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    score REAL NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, metric_name),
    FOREIGN KEY (run_id, case_id) REFERENCES eval_case_results(run_id, case_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_eval_case_scores_lookup
    ON eval_case_scores (scope_key, case_id, metric_name, recorded_at ASC);

CREATE INDEX IF NOT EXISTS idx_eval_case_scores_dataset_metric
    ON eval_case_scores (scope_key, dataset_id, metric_name, recorded_at ASC);
"""


def _dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _iso_to_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def compute_metric_deltas(
    current: dict[str, float],
    previous: dict[str, float] | None,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Compute metric deltas and classify regressions vs improvements against previous."""
    if not previous:
        return {}, [], []

    deltas: dict[str, float] = {}
    regressed: list[str] = []
    improved: list[str] = []

    for key, cur_val in current.items():
        if key not in previous:
            continue
        delta = round(cur_val - previous[key], 6)
        deltas[key] = delta
        if key in _NEUTRAL_METRICS or abs(delta) <= _DELTA_EPSILON:
            continue
        if key in _LOWER_IS_BETTER_METRICS:
            if delta > _DELTA_EPSILON:
                regressed.append(key)
            elif delta < -_DELTA_EPSILON:
                improved.append(key)
        else:
            if delta < -_DELTA_EPSILON:
                regressed.append(key)
            elif delta > _DELTA_EPSILON:
                improved.append(key)

    return deltas, regressed, improved


_compute_metric_deltas = compute_metric_deltas


class EvalRunStore:
    """Thread-safe SQLite repository for evaluation runs, case scores, and history."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = RLock()
        if db_path != ":memory:" and not db_path.startswith("file:"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    @property
    def db_path(self) -> str:
        """Return configured SQLite database path."""
        return self._db_path

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _row_to_run(
        self,
        row: sqlite3.Row,
        case_results: list[EvalCaseResult],
    ) -> EvalRunRecord:
        metrics_raw = json.loads(str(row["metrics_json"]))
        metrics = {str(k): float(v) for k, v in metrics_raw.items()}
        created_at = _iso_to_dt(str(row["created_at"]))
        assert created_at is not None
        return EvalRunRecord(
            id=str(row["id"]),
            name=str(row["name"]),
            corpus_id=str(row["corpus_id"]),
            dataset_id=str(row["dataset_id"]) if row["dataset_id"] is not None else None,
            model=str(row["model"]),
            provider=str(row["provider"]) if row["provider"] is not None else None,
            status=EvalRunStatus(str(row["status"])),
            scope_key=str(row["scope_key"]),
            created_by=str(row["created_by"]),
            org_id=str(row["org_id"]) if row["org_id"] is not None else None,
            config=EvalRunConfig.model_validate_json(str(row["config_json"])),
            total_cases=int(row["total_cases"]),
            completed_cases=int(row["completed_cases"]),
            failed_cases=int(row["failed_cases"]),
            error=str(row["error"]) if row["error"] is not None else None,
            metrics=metrics,
            case_results=case_results,
            created_at=created_at,
            started_at=_iso_to_dt(str(row["started_at"])) if row["started_at"] else None,
            completed_at=_iso_to_dt(str(row["completed_at"])) if row["completed_at"] else None,
        )

    def _load_cases_for_runs(self, run_ids: Sequence[str]) -> dict[str, list[EvalCaseResult]]:
        if not run_ids:
            return {}
        placeholders = ",".join("?" for _ in run_ids)
        rows = self._conn.execute(
            f"""
            SELECT run_id, payload_json
            FROM eval_case_results
            WHERE run_id IN ({placeholders})
            ORDER BY run_id ASC, case_index ASC
            """,
            tuple(run_ids),
        ).fetchall()
        grouped: dict[str, list[EvalCaseResult]] = {run_id: [] for run_id in run_ids}
        for row in rows:
            grouped[str(row["run_id"])].append(
                EvalCaseResult.model_validate_json(str(row["payload_json"]))
            )
        return grouped

    def _replace_case_results(
        self,
        *,
        run_id: str,
        scope_key: str,
        dataset_id: str | None,
        corpus_id: str,
        model: str,
        recorded_at: str,
        case_results: Sequence[EvalCaseResult],
    ) -> None:
        self._conn.execute("DELETE FROM eval_case_results WHERE run_id = ?", (run_id,))
        for idx, result in enumerate(case_results):
            self._insert_or_replace_case(
                run_id=run_id,
                case_index=idx,
                scope_key=scope_key,
                dataset_id=dataset_id,
                corpus_id=corpus_id,
                model=model,
                recorded_at=recorded_at,
                result=result,
            )

    def _insert_or_replace_case(
        self,
        *,
        run_id: str,
        case_index: int,
        scope_key: str,
        dataset_id: str | None,
        corpus_id: str,
        model: str,
        recorded_at: str,
        result: EvalCaseResult,
    ) -> None:
        scores_json = json.dumps(result.scores)
        payload_json = result.model_dump_json()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO eval_case_results (
                run_id, case_index, case_id, scope_key, dataset_id, corpus_id, model,
                question, expected_answer, generated_answer, status, error,
                latency_ms, retrieval_latency_ms, generation_latency_ms, ttft_ms,
                prompt_tokens, completion_tokens, total_tokens, cost_usd,
                scores_json, payload_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                case_index,
                result.case_id,
                scope_key,
                dataset_id,
                corpus_id,
                model,
                result.question,
                result.expected_answer,
                result.generated_answer,
                str(result.status),
                result.error,
                result.latency_ms,
                result.retrieval_latency_ms,
                result.generation_latency_ms,
                result.ttft_ms,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
                result.cost_usd,
                scores_json,
                payload_json,
                recorded_at,
            ),
        )
        self._conn.execute(
            "DELETE FROM eval_case_scores WHERE run_id = ? AND case_id = ?",
            (run_id, result.case_id),
        )
        if result.scores:
            self._conn.executemany(
                """
                INSERT INTO eval_case_scores (
                    run_id, case_id, scope_key, dataset_id, corpus_id, model,
                    metric_name, score, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        result.case_id,
                        scope_key,
                        dataset_id,
                        corpus_id,
                        model,
                        metric_name,
                        float(score_value),
                        recorded_at,
                    )
                    for metric_name, score_value in result.scores.items()
                ],
            )

    def create(
        self,
        *,
        name: str,
        corpus_id: str,
        model: str,
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
        dataset_id: str | None = None,
        config: EvalRunConfig | None = None,
        total_cases: int = 0,
        provider: str | None = None,
    ) -> EvalRunRecord:
        """Create and persist a new scoped EvalRunRecord."""
        run = EvalRunRecord(
            id=f"eval_{uuid4().hex[:12]}",
            name=name,
            corpus_id=corpus_id,
            dataset_id=dataset_id,
            model=model,
            provider=provider,
            status=EvalRunStatus.QUEUED,
            scope_key=scope_key,
            created_by=created_by,
            org_id=org_id,
            config=config or EvalRunConfig(),
            total_cases=total_cases,
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO eval_runs (
                    id, scope_key, created_by, org_id, name, corpus_id, dataset_id,
                    model, provider, status, config_json, total_cases,
                    completed_cases, failed_cases, error, metrics_json,
                    created_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.scope_key,
                    run.created_by,
                    run.org_id,
                    run.name,
                    run.corpus_id,
                    run.dataset_id,
                    run.model,
                    run.provider,
                    str(run.status),
                    run.config.model_dump_json(),
                    run.total_cases,
                    run.completed_cases,
                    run.failed_cases,
                    run.error,
                    json.dumps(run.metrics),
                    _dt_to_iso(run.created_at),
                    _dt_to_iso(run.started_at),
                    _dt_to_iso(run.completed_at),
                ),
            )
        return run

    def get(self, run_id: str, *, scope_key: str | None = None) -> EvalRunRecord | None:
        """Fetch an eval run and its persisted case results, enforcing optional scope_key."""
        with self._lock:
            if scope_key is not None:
                row = self._conn.execute(
                    "SELECT * FROM eval_runs WHERE id = ? AND scope_key = ?",
                    (run_id, scope_key),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM eval_runs WHERE id = ?",
                    (run_id,),
                ).fetchone()
            if row is None:
                return None
            cases = self._load_cases_for_runs([run_id]).get(run_id, [])
            return self._row_to_run(row, cases)

    def list_runs(
        self,
        *,
        scope_key: str | None = None,
        corpus_id: str | None = None,
        dataset_id: str | None = None,
        model: str | None = None,
        status: EvalRunStatus | None = None,
        limit: int | None = None,
    ) -> list[EvalRunRecord]:
        """List eval runs filtered by scope_key and optional corpus/dataset/model/status."""
        clauses: list[str] = []
        params: list[object] = []
        if scope_key is not None:
            clauses.append("scope_key = ?")
            params.append(scope_key)
        if corpus_id is not None:
            clauses.append("corpus_id = ?")
            params.append(corpus_id)
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = "LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM eval_runs
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                {limit_sql}
                """,
                tuple(params),
            ).fetchall()
            run_ids = [str(row["id"]) for row in rows]
            cases_by_run = self._load_cases_for_runs(run_ids)
            return [self._row_to_run(row, cases_by_run.get(str(row["id"]), [])) for row in rows]

    def mark_running(
        self,
        run_id: str,
        *,
        total_cases: int,
        scope_key: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        config: EvalRunConfig | None = None,
    ) -> EvalRunRecord | None:
        """Transition an eval run into RUNNING state and reset persisted execution data."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            if scope_key is not None and str(row["scope_key"]) != scope_key:
                return None

            next_provider = provider if provider is not None else row["provider"]
            next_model = model if model is not None else str(row["model"])
            next_config_json = (
                config.model_dump_json() if config is not None else str(row["config_json"])
            )
            started_iso = _dt_to_iso(datetime.now(UTC))

            self._conn.execute("DELETE FROM eval_case_results WHERE run_id = ?", (run_id,))
            self._conn.execute(
                """
                UPDATE eval_runs
                SET status = ?,
                    provider = ?,
                    model = ?,
                    config_json = ?,
                    total_cases = ?,
                    completed_cases = 0,
                    failed_cases = 0,
                    error = NULL,
                    metrics_json = '{}',
                    started_at = ?,
                    completed_at = NULL
                WHERE id = ?
                """,
                (
                    str(EvalRunStatus.RUNNING),
                    next_provider,
                    next_model,
                    next_config_json,
                    total_cases,
                    started_iso,
                    run_id,
                ),
            )
        return self.get(run_id, scope_key=scope_key)

    def record_case_result(self, run_id: str, result: EvalCaseResult) -> EvalRunRecord | None:
        """Persist a finished case result + per-question scores and update progress counters."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None

            existing_idx = self._conn.execute(
                "SELECT case_index FROM eval_case_results WHERE run_id = ? AND case_id = ?",
                (run_id, result.case_id),
            ).fetchone()
            if existing_idx is not None:
                case_index = int(existing_idx["case_index"])
            else:
                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(case_index), -1) AS max_idx "
                    "FROM eval_case_results WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                case_index = int(max_row["max_idx"]) + 1 if max_row is not None else 0

            recorded_at = _dt_to_iso(datetime.now(UTC))
            assert recorded_at is not None
            self._insert_or_replace_case(
                run_id=run_id,
                case_index=case_index,
                scope_key=str(row["scope_key"]),
                dataset_id=str(row["dataset_id"]) if row["dataset_id"] is not None else None,
                corpus_id=str(row["corpus_id"]),
                model=str(row["model"]),
                recorded_at=recorded_at,
                result=result,
            )

            counts = self._conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS completed_count,
                    SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS failed_count
                FROM eval_case_results
                WHERE run_id = ?
                """,
                (str(EvalCaseStatus.COMPLETED), str(EvalCaseStatus.FAILED), run_id),
            ).fetchone()
            completed_count = int(counts["completed_count"] or 0) if counts is not None else 0
            failed_count = int(counts["failed_count"] or 0) if counts is not None else 0

            self._conn.execute(
                "UPDATE eval_runs SET completed_cases = ?, failed_cases = ? WHERE id = ?",
                (completed_count, failed_count, run_id),
            )
        return self.get(run_id)

    def finalize_run(
        self,
        run_id: str,
        *,
        status: EvalRunStatus,
        metrics: dict[str, float],
        case_results: list[EvalCaseResult] | None = None,
        error: str | None = None,
    ) -> EvalRunRecord | None:
        """Finalize an eval run with terminal status, ordered results, and aggregate metrics."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None

            completed_at_iso = _dt_to_iso(datetime.now(UTC))
            assert completed_at_iso is not None

            if case_results is not None:
                self._replace_case_results(
                    run_id=run_id,
                    scope_key=str(row["scope_key"]),
                    dataset_id=str(row["dataset_id"]) if row["dataset_id"] is not None else None,
                    corpus_id=str(row["corpus_id"]),
                    model=str(row["model"]),
                    recorded_at=completed_at_iso,
                    case_results=case_results,
                )
                completed_count = sum(
                    1 for item in case_results if item.status == EvalCaseStatus.COMPLETED
                )
                failed_count = sum(
                    1 for item in case_results if item.status == EvalCaseStatus.FAILED
                )
            else:
                completed_count = int(row["completed_cases"])
                failed_count = int(row["failed_cases"])

            self._conn.execute(
                """
                UPDATE eval_runs
                SET status = ?,
                    metrics_json = ?,
                    completed_cases = ?,
                    failed_cases = ?,
                    error = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    str(status),
                    json.dumps(dict(metrics)),
                    completed_count,
                    failed_count,
                    error,
                    completed_at_iso,
                    run_id,
                ),
            )
        return self.get(run_id)

    def update_scores(
        self,
        run_id: str,
        *,
        scope_key: str,
        case_results: list[EvalCaseResult],
        metrics: dict[str, float],
    ) -> EvalRunRecord | None:
        """Persist updated per-case scores/judge details and aggregate metrics on a run."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM eval_runs WHERE id = ? AND scope_key = ?",
                (run_id, scope_key),
            ).fetchone()
            if row is None:
                return None

            recorded_at = (
                str(row["completed_at"])
                if row["completed_at"] is not None
                else str(row["created_at"])
            )
            self._replace_case_results(
                run_id=run_id,
                scope_key=str(row["scope_key"]),
                dataset_id=str(row["dataset_id"]) if row["dataset_id"] is not None else None,
                corpus_id=str(row["corpus_id"]),
                model=str(row["model"]),
                recorded_at=recorded_at,
                case_results=case_results,
            )
            self._conn.execute(
                "UPDATE eval_runs SET metrics_json = ? WHERE id = ?",
                (json.dumps(dict(metrics)), run_id),
            )
        return self.get(run_id, scope_key=scope_key)

    def update_status(
        self,
        run_id: str,
        *,
        status: EvalRunStatus,
        scope_key: str | None = None,
        metrics: dict[str, float] | None = None,
        error: str | None = None,
    ) -> EvalRunRecord | None:
        """Update run status and optional metrics if the run exists within scope."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            if scope_key is not None and str(row["scope_key"]) != scope_key:
                return None

            terminal = status in {
                EvalRunStatus.COMPLETED,
                EvalRunStatus.FAILED,
                EvalRunStatus.CANCELLED,
            }
            next_metrics = json.dumps(dict(metrics)) if metrics is not None else str(
                row["metrics_json"]
            )
            next_error = error if error is not None else row["error"]
            next_completed = (
                _dt_to_iso(datetime.now(UTC))
                if terminal
                else (str(row["completed_at"]) if row["completed_at"] is not None else None)
            )
            self._conn.execute(
                """
                UPDATE eval_runs
                SET status = ?, metrics_json = ?, error = ?, completed_at = ?
                WHERE id = ?
                """,
                (str(status), next_metrics, next_error, next_completed, run_id),
            )
        return self.get(run_id, scope_key=scope_key)

    def delete(self, run_id: str, *, scope_key: str | None = None) -> bool:
        """Delete an eval run and its persisted case results/scores within scope."""
        with self._lock, self._conn:
            if scope_key is not None:
                cur = self._conn.execute(
                    "DELETE FROM eval_runs WHERE id = ? AND scope_key = ?",
                    (run_id, scope_key),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM eval_runs WHERE id = ?",
                    (run_id,),
                )
            return cur.rowcount > 0

    def clear(self) -> None:
        """Remove all persisted eval runs, case results, and scores."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM eval_runs")

    def get_run_history(
        self,
        *,
        scope_key: str,
        dataset_id: str | None = None,
        corpus_id: str | None = None,
        model: str | None = None,
        status: EvalRunStatus | None = None,
        include_incomplete: bool = False,
        limit: int = 50,
    ) -> EvalRunHistoryResponse:
        """Return chronological run history with metric deltas and latest-pair case counts."""
        clauses: list[str] = ["scope_key = ?"]
        params: list[object] = [scope_key]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if corpus_id is not None:
            clauses.append("corpus_id = ?")
            params.append(corpus_id)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        elif not include_incomplete:
            clauses.append("status IN (?, ?)")
            params.extend([str(EvalRunStatus.COMPLETED), str(EvalRunStatus.FAILED)])

        where_sql = " AND ".join(clauses)

        with self._lock:
            rows_desc = self._conn.execute(
                f"""
                SELECT * FROM eval_runs
                WHERE {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
            rows = list(reversed(rows_desc))

            points: list[EvalRunHistoryPoint] = []
            prev_metrics: dict[str, float] | None = None
            for row in rows:
                metrics_raw = json.loads(str(row["metrics_json"]))
                metrics = {str(k): float(v) for k, v in metrics_raw.items()}
                deltas, regressed, improved = _compute_metric_deltas(metrics, prev_metrics)
                created_at = _iso_to_dt(str(row["created_at"]))
                assert created_at is not None
                points.append(
                    EvalRunHistoryPoint(
                        run_id=str(row["id"]),
                        name=str(row["name"]),
                        corpus_id=str(row["corpus_id"]),
                        dataset_id=(
                            str(row["dataset_id"]) if row["dataset_id"] is not None else None
                        ),
                        model=str(row["model"]),
                        provider=str(row["provider"]) if row["provider"] is not None else None,
                        status=EvalRunStatus(str(row["status"])),
                        total_cases=int(row["total_cases"]),
                        completed_cases=int(row["completed_cases"]),
                        failed_cases=int(row["failed_cases"]),
                        metrics=metrics,
                        metric_deltas=deltas,
                        regressed_metrics=regressed,
                        improved_metrics=improved,
                        created_at=created_at,
                        started_at=(
                            _iso_to_dt(str(row["started_at"])) if row["started_at"] else None
                        ),
                        completed_at=(
                            _iso_to_dt(str(row["completed_at"])) if row["completed_at"] else None
                        ),
                    )
                )
                prev_metrics = metrics

            latest_run_id = points[-1].run_id if points else None
            previous_run_id = points[-2].run_id if len(points) >= 2 else None
            regressed_cases_count = 0
            improved_cases_count = 0

            if previous_run_id is not None and latest_run_id is not None:
                regressed_cases_count, improved_cases_count = self._count_case_changes(
                    previous_run_id=previous_run_id,
                    latest_run_id=latest_run_id,
                )

        return EvalRunHistoryResponse(
            dataset_id=dataset_id,
            corpus_id=corpus_id,
            model=model,
            total_runs=len(points),
            runs=points,
            latest_run_id=latest_run_id,
            previous_run_id=previous_run_id,
            regressed_cases_count=regressed_cases_count,
            improved_cases_count=improved_cases_count,
        )

    def _count_case_changes(
        self,
        *,
        previous_run_id: str,
        latest_run_id: str,
    ) -> tuple[int, int]:
        rows = self._conn.execute(
            """
            SELECT
                prev.case_id AS case_id,
                prev.status AS prev_status,
                curr.status AS curr_status,
                prev.scores_json AS prev_scores_json,
                curr.scores_json AS curr_scores_json
            FROM eval_case_results AS prev
            INNER JOIN eval_case_results AS curr
                ON prev.case_id = curr.case_id
            WHERE prev.run_id = ? AND curr.run_id = ?
            """,
            (previous_run_id, latest_run_id),
        ).fetchall()

        regressed_count = 0
        improved_count = 0
        for row in rows:
            prev_status = EvalCaseStatus(str(row["prev_status"]))
            curr_status = EvalCaseStatus(str(row["curr_status"]))
            if prev_status == EvalCaseStatus.COMPLETED and curr_status == EvalCaseStatus.FAILED:
                regressed_count += 1
                continue
            if prev_status == EvalCaseStatus.FAILED and curr_status == EvalCaseStatus.COMPLETED:
                improved_count += 1
                continue

            prev_scores = {
                str(k): float(v) for k, v in json.loads(str(row["prev_scores_json"])).items()
            }
            curr_scores = {
                str(k): float(v) for k, v in json.loads(str(row["curr_scores_json"])).items()
            }
            deltas, regressed, improved = _compute_metric_deltas(curr_scores, prev_scores)
            if regressed and not improved:
                regressed_count += 1
            elif improved and not regressed:
                improved_count += 1
            elif regressed and improved and deltas:
                mean_delta = sum(deltas.values()) / len(deltas)
                if mean_delta < -_DELTA_EPSILON:
                    regressed_count += 1
                elif mean_delta > _DELTA_EPSILON:
                    improved_count += 1

        return regressed_count, improved_count

    def get_case_history(
        self,
        case_id: str,
        *,
        scope_key: str,
        dataset_id: str | None = None,
        corpus_id: str | None = None,
        model: str | None = None,
        metric: str | None = None,
        limit: int = 50,
    ) -> EvalCaseHistoryResponse:
        """Return chronological per-question score history across persisted eval runs."""
        clauses: list[str] = ["c.scope_key = ?", "c.case_id = ?"]
        params: list[object] = [scope_key, case_id]
        if dataset_id is not None:
            clauses.append("c.dataset_id = ?")
            params.append(dataset_id)
        if corpus_id is not None:
            clauses.append("c.corpus_id = ?")
            params.append(corpus_id)
        if model is not None:
            clauses.append("c.model = ?")
            params.append(model)

        where_sql = " AND ".join(clauses)

        with self._lock:
            rows_desc = self._conn.execute(
                f"""
                SELECT
                    c.run_id,
                    r.name AS run_name,
                    c.dataset_id,
                    c.corpus_id,
                    c.model,
                    c.question,
                    c.status,
                    c.scores_json,
                    c.latency_ms,
                    c.total_tokens,
                    c.cost_usd,
                    c.recorded_at
                FROM eval_case_results AS c
                INNER JOIN eval_runs AS r
                    ON r.id = c.run_id
                WHERE {where_sql}
                ORDER BY r.created_at DESC, r.rowid DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
            rows = list(reversed(rows_desc))

        entries: list[EvalCaseHistoryEntry] = []
        prev_scores: dict[str, float] | None = None
        question_text: str | None = None

        for row in rows:
            question_text = str(row["question"])
            raw_scores = {
                str(k): float(v) for k, v in json.loads(str(row["scores_json"])).items()
            }
            scores = (
                {metric: raw_scores[metric]}
                if metric is not None and metric in raw_scores
                else ({} if metric is not None else raw_scores)
            )
            deltas, regressed, improved = _compute_metric_deltas(scores, prev_scores)
            recorded_at = _iso_to_dt(str(row["recorded_at"]))
            assert recorded_at is not None
            entries.append(
                EvalCaseHistoryEntry(
                    run_id=str(row["run_id"]),
                    run_name=str(row["run_name"]),
                    dataset_id=str(row["dataset_id"]) if row["dataset_id"] is not None else None,
                    corpus_id=str(row["corpus_id"]),
                    model=str(row["model"]),
                    status=EvalCaseStatus(str(row["status"])),
                    scores=scores,
                    score_deltas=deltas,
                    regressed_metrics=regressed,
                    improved_metrics=improved,
                    latency_ms=float(row["latency_ms"]),
                    total_tokens=int(row["total_tokens"]),
                    cost_usd=float(row["cost_usd"]) if row["cost_usd"] is not None else None,
                    recorded_at=recorded_at,
                )
            )
            prev_scores = scores

        return EvalCaseHistoryResponse(
            case_id=case_id,
            question=question_text,
            total_entries=len(entries),
            entries=entries,
        )
